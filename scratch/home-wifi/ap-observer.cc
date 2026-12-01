#include "ap-observer.h"

#include "ns3/ap-wifi-mac.h"
#include "ns3/ipv4-l3-protocol.h"
#include "ns3/qos-utils.h"
#include "ns3/queue-disc.h"
#include "ns3/sequence-number.h"
#include "ns3/simulator.h"
#include "ns3/tcp-header.h"
#include "ns3/udp-header.h"
#include "ns3/wifi-mac-queue.h"
#include "ns3/wifi-mpdu.h"
#include "ns3/wifi-net-device.h"
#include "ns3/wifi-phy-state-helper.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(ApObserver);

namespace
{

/** Connection-tracking timeouts, the Linux nf_conntrack defaults except for idle TCP, whose
 * 5-day default would keep every connection whose FIN was lost; 300 s still outlasts any idle
 * connection the scenario keeps open. */
const Time kTcpIdleTimeout = Seconds(300);
const Time kUdpTimeout = Seconds(30);        // one-way UDP flow
const Time kUdpStreamTimeout = Seconds(120); // UDP flow seen in both directions

/** Mean of count samples, or NaN when there are none. */
double
Mean(double sum, uint64_t count)
{
    return count > 0 ? sum / count : std::numeric_limits<double>::quiet_NaN();
}

double
Ms(Time t)
{
    return t.GetSeconds() * 1e3;
}

/** Column of the reported PHY states, or -1 for SWITCHING/SLEEP/OFF. */
int
StateColumn(WifiPhyState state)
{
    switch (state)
    {
    case WifiPhyState::IDLE:
        return 0;
    case WifiPhyState::CCA_BUSY:
        return 1;
    case WifiPhyState::TX:
        return 2;
    case WifiPhyState::RX:
        return 3;
    default:
        return -1;
    }
}

/** Backlog and cumulative drops of a queue disc. Packets bypass a multi-queue root (mq) and go
 * straight to its children, so those are summed instead.
 */
void
QueueDiscTotals(Ptr<QueueDisc> root, uint64_t& bytes, uint64_t& packets, uint64_t& drops)
{
    bytes = packets = drops = 0;
    if (!root)
    {
        return;
    }
    std::vector<Ptr<QueueDisc>> discs{root};
    if (root->GetWakeMode() == QueueDisc::WAKE_CHILD)
    {
        discs.clear();
        for (std::size_t i = 0; i < root->GetNQueueDiscClasses(); ++i)
        {
            discs.push_back(root->GetQueueDiscClass(i)->GetQueueDisc());
        }
    }
    for (const auto& disc : discs)
    {
        bytes += disc->GetNBytes();
        packets += disc->GetNPackets();
        drops += disc->GetStats().nTotalDroppedPackets;
    }
}

} // namespace

TypeId
ApObserver::GetTypeId()
{
    static TypeId tid = TypeId("ns3::ApObserver").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

/** Index the clients, connect the AP's PHY and MAC traces and open both CSV files. */
void
ApObserver::Setup(const HomeConfig& cfg, const Inputs& inputs, const std::string& directory)
{
    m_cfg = cfg;
    m_in = inputs;
    m_interval = MilliSeconds(cfg.sampleIntervalMs);
    m_apMac = DynamicCast<ApWifiMac>(inputs.apDevice->GetMac());
    m_apPhy = inputs.apDevice->GetPhy();
    m_radio[0].phy = m_apPhy;
    m_radio[0].mac = m_apMac;
    if (inputs.apDevice24)
    {
        m_radio[1].phy = inputs.apDevice24->GetPhy();
        m_radio[1].mac = DynamicCast<ApWifiMac>(inputs.apDevice24->GetMac());
    }
    const std::size_t n = inputs.clients.size();
    for (std::size_t c = 0; c < n; ++c)
    {
        m_clientByMac[inputs.clientDevices[c]->GetMac()->GetAddress()] = c;
        m_clientByIp[inputs.clientAddrs[c]] = c;
    }
    m_bin.assign(n, ClientBin{});
    m_prevOfferedDl.assign(n, 0);
    m_prevOfferedUl.assign(n, 0);
    m_prevRetx.assign(n, 0);

    // Per-client traces come from both radios; PHY state is accounted per radio.
    for (const Radio& radio : m_radio)
    {
        if (!radio.phy)
        {
            continue;
        }
        radio.phy->TraceConnectWithoutContext("PhyTxPsduBegin", MakeCallback(&ApObserver::TxPsdu, this));
        radio.phy->GetState()->TraceConnectWithoutContext("RxOutcome",
                                                          MakeCallback(&ApObserver::RxOutcome, this));
        radio.mac->TraceConnectWithoutContext("AckedMpdu", MakeCallback(&ApObserver::Acked, this));
        radio.mac->TraceConnectWithoutContext("NAckedMpdu", MakeCallback(&ApObserver::Nacked, this));
        radio.mac->TraceConnectWithoutContext("DroppedMpdu", MakeCallback(&ApObserver::Dropped, this));
        radio.mac->TraceConnectWithoutContext("MpduResponseTimeout",
                                              MakeCallback(&ApObserver::MpduTimeout, this));
        radio.mac->TraceConnectWithoutContext("PsduResponseTimeout",
                                              MakeCallback(&ApObserver::PsduTimeout, this));
    }
    m_radio[0].phy->GetState()->TraceConnectWithoutContext("State", MakeCallback(&ApObserver::PhyState, this));
    if (m_radio[1].phy)
    {
        m_radio[1].phy->GetState()->TraceConnectWithoutContext("State",
                                                               MakeCallback(&ApObserver::PhyState24, this));
    }
    if (inputs.apNode)
    {
        inputs.apNode->GetObject<Ipv4L3Protocol>()->TraceConnectWithoutContext(
            "UnicastForward", MakeCallback(&ApObserver::Forwarded, this));
    }

    m_clientCsv.open(directory + "/client-bins.csv");
    NS_ABORT_MSG_IF(!m_clientCsv, "cannot open " << directory << "/client-bins.csv");
    m_clientCsv << "time_s,client,"
                   "present,sta_associated,activity,offered_dl_bytes,offered_ul_bytes,"
                   "local_loss_db,distance_m,"
                   "e2e_dl_bytes,e2e_ul_bytes,e2e_dl_pkts,e2e_ul_pkts,e2e_dl_delay_ms,"
                   "e2e_ul_delay_ms,e2e_dl_lost,e2e_ul_lost,"
                   "tcp_flows,tcp_srtt_ms,tcp_cwnd_bytes,tcp_retx,"
                   "ul_ppdus,ul_rssi_dbm,ul_snr_db,ul_mcs,ul_phy_mbps,dl_ppdus,dl_mcs,dl_phy_mbps,"
                   "ul_mpdus,ul_retries,dl_mpdus,dl_retries,"
                   "dl_airtime_ms,ul_airtime_ms,dl_acked_bytes,ul_rx_bytes,dl_failed_mpdus,"
                   "dl_dropped_mpdus,dl_mac_delay_ms,ap_queue_bytes,ap_queue_pkts,ap_associated,band,"
                   "ap_rtt_lan_ms,ap_rtt_wan_ms,ap_tcp_conns,ap_udp_conns,ap_active_conns,ap_new_conns,"
                   "dl_acked_mpdus,ap_rtt_lan_n,ap_rtt_wan_n\n";
    m_apCsv.open(directory + "/ap-bins.csv");
    NS_ABORT_MSG_IF(!m_apCsv, "cannot open " << directory << "/ap-bins.csv");
    m_apCsv << "time_s,present_clients,active_clients,neighbors_on,waveform_on,"
               "associated_clients,transmitting_clients,idle_frac,cca_busy_frac,rx_frac,tx_frac,"
               "obss_airtime_ms,obss_ppdus,rx_failed_ppdus,bcast_airtime_ms,"
               "qdisc_bytes,qdisc_pkts,qdisc_drops,associated_clients_24,idle_frac_24,cca_busy_frac_24,"
               "rx_frac_24,tx_frac_24\n";
}

/** Discard everything observed before start and write a row at the end of every bin. */
void
ApObserver::Start(Time start)
{
    m_start = start;
    for (Radio& radio : m_radio)
    {
        radio.credited = start;
    }
    Simulator::Schedule(start, [this]() {
        m_bin.assign(m_bin.size(), ClientBin{});
        m_obssAirtime = m_bcastAirtime = Time();
        m_obssPpdus = m_rxFailedPpdus = 0;
        for (const auto& [id, s] : m_in.monitor->GetFlowStats())
        {
            const uint64_t dropped =
                std::accumulate(s.packetsDropped.begin(), s.packetsDropped.end(), uint64_t{0});
            m_flows[id] = {s.rxBytes, s.rxPackets, s.lostPackets, dropped, s.delaySum};
        }
        for (std::size_t c = 0; c < m_bin.size(); ++c)
        {
            const ClientState& state = m_in.clients[c]->GetState();
            m_prevOfferedDl[c] = state.offeredDl;
            m_prevOfferedUl[c] = state.offeredUl;
            m_prevRetx[c] = state.tcpRetransmissions;
        }
        uint64_t bytes;
        uint64_t packets;
        QueueDiscTotals(m_in.apQueueDisc, bytes, packets, m_prevQdiscDrops);
        QueueDiscTotals(m_in.apQueueDisc24, bytes, packets, m_prevQdiscDrops24);
        for (std::size_t c = 0; c < m_bin.size(); ++c)
        {
            m_bin[c] = ClientBin{};
        }
        Simulator::Schedule(m_interval, &ApObserver::Sample, this);
    });
}

uint64_t
ApObserver::Finish()
{
    m_clientCsv.close();
    m_apCsv.close();
    return m_bins;
}

int
ApObserver::ClientOf(const Mac48Address& address) const
{
    const auto it = m_clientByMac.find(address);
    return it == m_clientByMac.end() ? -1 : it->second;
}

/**
 * Downlink PPDU from an AP radio: airtime to each receiver, and MCS/retries of data MPDUs. An
 * OFDMA (HE MU) PPDU carries one PSDU per user on its own resource unit; each user is charged
 * an equal share of the PPDU's airtime and its own MCS and rate.
 */
void
ApObserver::TxPsdu(WifiConstPsduMap psduMap, WifiTxVector txVector, double txPowerW)
{
    const bool radio24 = m_radio[1].mac && psduMap.begin()->second->GetAddr2() == m_radio[1].mac->GetAddress();
    const WifiPhyBand band = radio24 ? m_radio[1].phy->GetPhyBand() : m_apPhy->GetPhyBand();
    const Time airtime = WifiPhy::CalculateTxDuration(psduMap, txVector, band);
    const bool mu = txVector.IsMu();
    const Time share = airtime / static_cast<int64_t>(psduMap.size());
    for (const auto& [staId, psdu] : psduMap)
    {
        const int c = ClientOf(psdu->GetAddr1());
        if (c < 0)
        {
            if (psdu->GetAddr1().IsGroup())
            {
                m_bcastAirtime += share;
            }
            continue;
        }
        ClientBin& b = m_bin[c];
        ++b.dlPpdus;
        b.dlAirtime += share;
        bool data = false;
        for (std::size_t i = 0; i < psdu->GetNMpdus(); ++i)
        {
            const WifiMacHeader& hdr = psdu->GetHeader(i);
            if (hdr.IsData())
            {
                data = true;
                ++b.dlMpdus;
                b.dlRetries += hdr.IsRetry();
            }
        }
        // An MU PPDU names each user's MCS in its user info; skip users it does not list.
        if (!data || (mu && !txVector.GetHeMuUserInfoMap().contains(staId)))
        {
            continue;
        }
        const WifiMode mode = mu ? txVector.GetMode(staId) : txVector.GetMode();
        if (mode.GetModulationClass() >= WIFI_MOD_CLASS_HT)
        {
            ++b.dlDataPpdus;
            b.dlMcsSum += mode.GetMcsValue();
            b.dlRateSum += (mu ? mode.GetDataRate(txVector, staId) : mode.GetDataRate(txVector)) / 1e6;
        }
    }
}

/**
 * PPDU received by the AP (its PHY header was decoded). Frames from a client give its uplink
 * signal, airtime and MPDU counts (including Block Acks, so downlink-only clients still have
 * RSSI samples). Frames neither from a client nor addressed to the AP belong to another BSS.
 *
 * A PPDU whose payload fails cannot be attributed to a client. An HE PPDU still names its BSS
 * in the PHY header (BSS color, HE-SIG-A), so its airtime counts as OBSS airtime when it
 * belongs to another BSS; the PSDU addresses stand in for the color, which this scenario does
 * not configure. Without this, OBSS airtime missed most neighbor PPDUs: at the AP their
 * high-MCS payloads usually fail behind the apartment wall.
 */
void
ApObserver::RxOutcome(Ptr<const WifiPpdu> ppdu,
                      RxSignalInfo signal,
                      const WifiTxVector& txVector,
                      const std::vector<bool>& statusPerMpdu)
{
    const Ptr<const WifiPsdu> psdu = ppdu->GetPsdu();
    const Time airtime = ppdu->GetTxDuration();
    const bool toAp = psdu->GetAddr1() == m_apMac->GetAddress() ||
                      (m_radio[1].mac && psdu->GetAddr1() == m_radio[1].mac->GetAddress());
    const bool otherBss = ClientOf(psdu->GetAddr2()) < 0 && !toAp;
    if (std::find(statusPerMpdu.begin(), statusPerMpdu.end(), true) == statusPerMpdu.end())
    {
        ++m_rxFailedPpdus; // payload undecodable: the AP cannot tell which client sent it
        if (otherBss && txVector.GetModulationClass() >= WIFI_MOD_CLASS_HE)
        {
            m_obssAirtime += airtime;
            ++m_obssPpdus;
        }
        return;
    }
    const int c = ClientOf(psdu->GetAddr2());
    if (c < 0)
    {
        if (otherBss)
        {
            m_obssAirtime += airtime;
            ++m_obssPpdus;
        }
        return;
    }
    ClientBin& b = m_bin[c];
    ++b.ulPpdus;
    b.ulRssiSum += signal.rssi;
    b.ulSnrSum += 10.0 * std::log10(signal.snr);
    b.ulAirtime += airtime;
    bool data = false;
    for (std::size_t i = 0; i < psdu->GetNMpdus() && i < statusPerMpdu.size(); ++i)
    {
        const WifiMacHeader& hdr = psdu->GetHeader(i);
        if (hdr.IsData() && statusPerMpdu[i])
        {
            data = true;
            ++b.ulMpdus;
            b.ulRetries += hdr.IsRetry();
            b.ulRxBytes += psdu->GetPayload(i)->GetSize();
        }
    }
    // An uplink OFDMA (HE TB) PPDU carries one user, named in its user info.
    const bool mu = txVector.IsMu();
    if (!data || (mu && txVector.GetHeMuUserInfoMap().empty()))
    {
        return;
    }
    const uint16_t staId = mu ? txVector.GetHeMuUserInfoMap().begin()->first : SU_STA_ID;
    const WifiMode mode = txVector.GetMode(staId);
    if (mode.GetModulationClass() >= WIFI_MOD_CLASS_HT)
    {
        ++b.ulDataPpdus;
        b.ulMcsSum += mode.GetMcsValue();
        b.ulRateSum += mode.GetDataRate(txVector, staId) / 1e6;
    }
}

/**
 * IDLE/CCA_BUSY/RX periods are logged when they end (a CCA_BUSY period that runs out only at
 * the next transition) and TX periods when they start, so the part already credited at a bin
 * boundary (see Sample) is skipped here.
 */
void
ApObserver::PhyState(Time start, Time duration, WifiPhyState state)
{
    Radio& radio = m_radio[0];
    const Time end = start + duration;
    radio.loggedEnd = std::max(radio.loggedEnd, end);
    AddStateTime(radio, std::max(start, radio.credited), end, state);
}

void
ApObserver::PhyState24(Time start, Time duration, WifiPhyState state)
{
    Radio& radio = m_radio[1];
    const Time end = start + duration;
    radio.loggedEnd = std::max(radio.loggedEnd, end);
    AddStateTime(radio, std::max(start, radio.credited), end, state);
}

void
ApObserver::AddStateTime(Radio& radio, Time from, Time to, WifiPhyState state)
{
    const int column = StateColumn(state);
    from = std::max(from, m_start);
    if (column < 0)
    {
        return;
    }
    while (from < to)
    {
        const int64_t bin = (from - m_start).GetTimeStep() / m_interval.GetTimeStep();
        const Time binEnd = m_start + m_interval * (bin + 1);
        const Time piece = std::min(to, binEnd) - from;
        radio.stateTime[bin][column] += piece;
        from += piece;
    }
}

void
ApObserver::Acked(Ptr<const WifiMpdu> mpdu)
{
    const int c = ClientOf(mpdu->GetHeader().GetAddr1());
    if (c >= 0 && mpdu->GetHeader().IsData())
    {
        m_bin[c].dlAckedBytes += mpdu->GetPacketSize();
        ++m_bin[c].dlAckedMpdus;
        m_bin[c].macDelaySum += Simulator::Now() - mpdu->GetTimestamp();
    }
}

void
ApObserver::Nacked(Ptr<const WifiMpdu> mpdu)
{
    const int c = ClientOf(mpdu->GetHeader().GetAddr1());
    if (c >= 0 && mpdu->GetHeader().IsData())
    {
        ++m_bin[c].dlFailed;
    }
}

void
ApObserver::Dropped(WifiMacDropReason reason, Ptr<const WifiMpdu> mpdu)
{
    const int c = ClientOf(mpdu->GetHeader().GetAddr1());
    if (c >= 0 && mpdu->GetHeader().IsData())
    {
        ++m_bin[c].dlDropped;
    }
}

void
ApObserver::MpduTimeout(uint8_t reason, Ptr<const WifiMpdu> mpdu, const WifiTxVector& txVector)
{
    Nacked(mpdu);
}

void
ApObserver::PsduTimeout(uint8_t reason, Ptr<const WifiPsdu> psdu, const WifiTxVector& txVector)
{
    for (auto it = psdu->begin(); it != psdu->end(); ++it)
    {
        Nacked(*it);
    }
}

/** Write one row per client and one AP row for the bin that ends now, then reset. */
void
ApObserver::Sample()
{
    const Time now = Simulator::Now();
    const int64_t bin = m_bins;
    const double t = now.GetSeconds();
    const std::size_t n = m_bin.size();

    const std::array<Time, 4> states = CloseBin(m_radio[0], bin, now);
    const std::array<Time, 4> states24 = m_radio[1].phy ? CloseBin(m_radio[1], bin, now) : std::array<Time, 4>{};

    struct EndToEnd
    {
        uint64_t bytes[2]{}, packets[2]{}, lost[2]{};
        double delayMs[2]{};
    };
    std::vector<EndToEnd> e2e(n);
    std::vector<std::array<uint64_t, 3>> conns(n);
    ConnectionCounts(conns);
    m_in.monitor->CheckForLostPackets();
    for (const auto& [id, s] : m_in.monitor->GetFlowStats())
    {
        FlowSnapshot& prev = m_flows[id];
        const uint64_t dropped =
            std::accumulate(s.packetsDropped.begin(), s.packetsDropped.end(), uint64_t{0});
        const Ipv4FlowClassifier::FiveTuple tuple = m_in.classifier->FindFlow(id);
        const auto dl = m_clientByIp.find(tuple.destinationAddress);
        const auto ul = m_clientByIp.find(tuple.sourceAddress);
        const bool downlink = dl != m_clientByIp.end();
        if (downlink || ul != m_clientByIp.end())
        {
            EndToEnd& e = e2e[downlink ? dl->second : ul->second];
            const int d = downlink ? 0 : 1;
            e.bytes[d] += s.rxBytes - prev.rxBytes;
            e.packets[d] += s.rxPackets - prev.rxPackets;
            // FlowMonitor stops tracking a packet dropped by a queue disc, the MAC or IP
            // without counting it in lostPackets; add those drops so that e2e_*_lost
            // means "dropped, or undelivered after the timeout" as documented.
            e.lost[d] += s.lostPackets - prev.lostPackets + dropped - prev.droppedPackets;
            e.delayMs[d] += Ms(s.delaySum - prev.delaySum);
        }
        prev = {s.rxBytes, s.rxPackets, s.lostPackets, dropped, s.delaySum};
    }

    uint32_t present = 0;
    uint32_t active = 0;
    uint32_t associated = 0;
    uint32_t associated24 = 0;
    uint32_t transmitting = 0;
    for (std::size_t c = 0; c < n; ++c)
    {
        const ClientState& st = m_in.clients[c]->GetState();
        const TcpSnapshot tcp = m_in.clients[c]->GetTcp();
        const ClientBin& b = m_bin[c];
        const EndToEnd& e = e2e[c];
        const Mac48Address mac = m_in.clientDevices[c]->GetMac()->GetAddress();
        const Ptr<ApWifiMac> apMac = MacOf(c);
        const bool apAssociated = apMac->IsAssociated(mac).has_value();
        const bool band24 = c < m_in.clientBand24.size() && m_in.clientBand24[c];
        uint64_t queueBytes = 0;
        uint64_t queuePackets = 0;
        for (uint8_t tid = 0; tid < 8; ++tid)
        {
            const WifiContainerQueueId queue(WIFI_QOSDATA_QUEUE, WifiRcvAddr::UNICAST, mac, std::nullopt, tid);
            const Ptr<WifiMacQueue> acQueue = apMac->GetTxopQueue(QosUtilsMapTidToAc(tid));
            queueBytes += acQueue->GetNBytes(queue);
            queuePackets += acQueue->GetNPackets(queue);
        }
        present += st.present;
        active += st.present && st.activity != Activity::Idle;
        associated += apAssociated;
        associated24 += apAssociated && band24;
        transmitting += b.dlMpdus + b.ulMpdus > 0;

        m_clientCsv << t << ',' << c << ',' << st.present << ',' << st.staAssociated << ','
                    << static_cast<int>(st.activity) << ',' << st.offeredDl - m_prevOfferedDl[c] << ','
                    << st.offeredUl - m_prevOfferedUl[c] << ',' << m_in.links[c]->GetLocalLossDb() << ','
                    << m_in.links[c]->GetDistanceM() << ',' << e.bytes[0] << ',' << e.bytes[1] << ','
                    << e.packets[0] << ',' << e.packets[1] << ',' << Mean(e.delayMs[0], e.packets[0])
                    << ',' << Mean(e.delayMs[1], e.packets[1]) << ',' << e.lost[0] << ',' << e.lost[1]
                    << ',' << tcp.flows << ',' << tcp.srttMs << ',' << tcp.cwndBytes << ','
                    << st.tcpRetransmissions - m_prevRetx[c] << ',' << b.ulPpdus << ','
                    << Mean(b.ulRssiSum, b.ulPpdus) << ',' << Mean(b.ulSnrSum, b.ulPpdus) << ','
                    << Mean(b.ulMcsSum, b.ulDataPpdus) << ',' << Mean(b.ulRateSum, b.ulDataPpdus) << ','
                    << b.dlPpdus << ',' << Mean(b.dlMcsSum, b.dlDataPpdus) << ','
                    << Mean(b.dlRateSum, b.dlDataPpdus) << ',' << b.ulMpdus << ',' << b.ulRetries << ','
                    << b.dlMpdus << ',' << b.dlRetries << ',' << Ms(b.dlAirtime) << ','
                    << Ms(b.ulAirtime) << ',' << b.dlAckedBytes << ',' << b.ulRxBytes << ','
                    << b.dlFailed << ',' << b.dlDropped << ','
                    << Mean(Ms(b.macDelaySum), b.dlAckedMpdus) << ',' << queueBytes << ','
                    << queuePackets << ',' << apAssociated << ',' << band24 << ','
                    << (b.rttLanN ? b.rttLanMin : std::numeric_limits<double>::quiet_NaN()) << ','
                    << (b.rttWanN ? b.rttWanMin : std::numeric_limits<double>::quiet_NaN()) << ','
                    << conns[c][0] << ',' << conns[c][1] << ',' << conns[c][2] << ',' << b.newFlows << ','
                    << b.dlAckedMpdus << ',' << b.rttLanN << ',' << b.rttWanN << '\n';
        m_prevOfferedDl[c] = st.offeredDl;
        m_prevOfferedUl[c] = st.offeredUl;
        m_prevRetx[c] = st.tcpRetransmissions;
    }

    uint32_t neighborsOn = 0;
    for (const auto& neighbor : m_in.neighbors)
    {
        neighborsOn += neighbor->IsOn();
    }
    uint64_t qdiscBytes;
    uint64_t qdiscPackets;
    uint64_t qdiscDrops;
    QueueDiscTotals(m_in.apQueueDisc, qdiscBytes, qdiscPackets, qdiscDrops);
    uint64_t bytes24;
    uint64_t packets24;
    uint64_t drops24;
    QueueDiscTotals(m_in.apQueueDisc24, bytes24, packets24, drops24);
    const double span = m_interval.GetSeconds();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const bool dual = static_cast<bool>(m_radio[1].phy);
    auto fraction24 = [&](int column) { return dual ? states24[column].GetSeconds() / span : nan; };
    m_apCsv << t << ',' << present << ',' << active << ',' << neighborsOn << ','
            << (m_in.waveform && m_in.waveform->IsOn()) << ',' << associated << ',' << transmitting
            << ',' << states[0].GetSeconds() / span << ',' << states[1].GetSeconds() / span << ','
            << states[3].GetSeconds() / span << ',' << states[2].GetSeconds() / span << ','
            << Ms(m_obssAirtime) << ',' << m_obssPpdus << ',' << m_rxFailedPpdus << ','
            << Ms(m_bcastAirtime) << ',' << qdiscBytes + bytes24 << ',' << qdiscPackets + packets24 << ','
            << qdiscDrops - m_prevQdiscDrops + drops24 - m_prevQdiscDrops24 << ','
            << (dual ? static_cast<double>(associated24) : nan) << ',' << fraction24(0) << ','
            << fraction24(1) << ',' << fraction24(3) << ',' << fraction24(2) << '\n';
    m_prevQdiscDrops = qdiscDrops;
    m_prevQdiscDrops24 = drops24;

    m_bin.assign(n, ClientBin{});
    m_obssAirtime = m_bcastAirtime = Time();
    m_obssPpdus = m_rxFailedPpdus = 0;
    ++m_bins;
    Simulator::Schedule(m_interval, &ApObserver::Sample, this);
}

/**
 * Credit the time since the radio's last logged PHY period. Every transition except a CCA_BUSY
 * period running out is logged, so that tail is CCA_BUSY up to the CCA end, then the current
 * state. Returns the bin's IDLE, CCA_BUSY, TX and RX times.
 */
std::array<Time, 4>
ApObserver::CloseBin(Radio& radio, int64_t bin, Time now)
{
    if (radio.loggedEnd < now)
    {
        const Ptr<WifiPhyStateHelper> helper = radio.phy->GetState();
        const WifiPhyState current = helper->GetState();
        const Time from = std::max(radio.loggedEnd, radio.credited);
        const Time split = current == WifiPhyState::IDLE
                               ? std::clamp(helper->GetLastTime({WifiPhyState::CCA_BUSY}), from, now)
                               : from;
        AddStateTime(radio, from, split, WifiPhyState::CCA_BUSY);
        AddStateTime(radio, split, now, current);
        radio.credited = now;
    }
    std::array<Time, 4> states{};
    if (const auto it = radio.stateTime.find(bin); it != radio.stateTime.end())
    {
        states = it->second;
    }
    radio.stateTime.erase(radio.stateTime.begin(), radio.stateTime.upper_bound(bin));
    return states;
}

Ptr<ApWifiMac>
ApObserver::MacOf(std::size_t c) const
{
    return c < m_in.clientBand24.size() && m_in.clientBand24[c] && m_radio[1].mac ? m_radio[1].mac : m_apMac;
}

/**
 * Passive TCP RTT, as a router measures it (pping, tcptrace): every TCP data segment the AP
 * forwards is remembered with its end sequence number, and the first ACK in the other direction
 * that covers it gives one sample, now minus the forwarding time of the newest covered segment.
 * Data to a client and its ACK give the AP-client RTT (Wi-Fi hop and the client's stack); data
 * from a client and the server's ACK give the AP-server RTT. Retransmitted data clears the
 * flow's pending segments (Karn's rule). Each bin reports its lowest sample (min RTT), which
 * excludes samples delayed by the receiver's delayed-ACK timer.
 */
/**
 * Connection tracking on forwarded packets. A TCP entry opens on a SYN without ACK (a packet of
 * an unknown connection, such as the last ACK after its FIN, opens nothing) and closes on a FIN
 * or RST in either direction; a UDP entry opens on any packet and expires after the UDP
 * timeout. Only the headers are read, which a router sees whatever the payload encryption.
 */
void
ApObserver::TrackConnection(const Ipv4Header& header, Ptr<const Packet> packet)
{
    const uint8_t protocol = header.GetProtocol();
    if (protocol != 6 && protocol != 17)
    {
        return;
    }
    const auto toClient = m_clientByIp.find(header.GetDestination());
    const auto fromClient = m_clientByIp.find(header.GetSource());
    if (toClient == m_clientByIp.end() && fromClient == m_clientByIp.end())
    {
        return;
    }
    const bool up = fromClient != m_clientByIp.end();
    const int client = up ? fromClient->second : toClient->second;
    uint16_t sport = 0;
    uint16_t dport = 0;
    uint8_t flags = 0;
    if (protocol == 6)
    {
        TcpHeader tcp;
        if (packet->PeekHeader(tcp) == 0)
        {
            return;
        }
        sport = tcp.GetSourcePort();
        dport = tcp.GetDestinationPort();
        flags = tcp.GetFlags();
    }
    else
    {
        UdpHeader udp;
        if (packet->PeekHeader(udp) == 0)
        {
            return;
        }
        sport = udp.GetSourcePort();
        dport = udp.GetDestinationPort();
    }
    const ConnKey key = up ? ConnKey{protocol, header.GetSource().Get(), sport, header.GetDestination().Get(), dport}
                           : ConnKey{protocol, header.GetDestination().Get(), dport, header.GetSource().Get(), sport};
    auto it = m_conns.find(key);
    if (it == m_conns.end())
    {
        const bool syn = (flags & TcpHeader::SYN) && !(flags & TcpHeader::ACK);
        if (protocol == 6 && !syn)
        {
            return;
        }
        Conn fresh;
        fresh.client = client;
        fresh.firstUp = up;
        it = m_conns.emplace(key, fresh).first;
        ++m_bin[client].newFlows;
    }
    Conn& conn = it->second;
    conn.replied = conn.replied || up != conn.firstUp;
    conn.last = Simulator::Now();
    conn.lastBin = m_bins;
    if (protocol == 6 && (flags & (TcpHeader::FIN | TcpHeader::RST)))
    {
        m_conns.erase(it);
    }
}

void
ApObserver::ConnectionCounts(std::vector<std::array<uint64_t, 3>>& counts)
{
    const Time now = Simulator::Now();
    for (auto it = m_conns.begin(); it != m_conns.end();)
    {
        const bool tcp = std::get<0>(it->first) == 6;
        const Time timeout = tcp ? kTcpIdleTimeout : it->second.replied ? kUdpStreamTimeout : kUdpTimeout;
        if (now - it->second.last > timeout)
        {
            it = m_conns.erase(it);
            continue;
        }
        auto& c = counts[it->second.client];
        ++c[tcp ? 0 : 1];
        c[2] += it->second.lastBin == m_bins;
        ++it;
    }
}

void
ApObserver::Forwarded(const Ipv4Header& header, Ptr<const Packet> packet, uint32_t interface)
{
    TrackConnection(header, packet);
    if (header.GetProtocol() != 6)
    {
        return;
    }
    const Ipv4Address src = header.GetSource();
    const Ipv4Address dst = header.GetDestination();
    const auto toClient = m_clientByIp.find(dst);
    const auto fromClient = m_clientByIp.find(src);
    if (toClient == m_clientByIp.end() && fromClient == m_clientByIp.end())
    {
        return;
    }
    TcpHeader tcp;
    if (packet->PeekHeader(tcp) == 0)
    {
        return;
    }
    const uint32_t payload = packet->GetSize() - tcp.GetSerializedSize();
    const Time now = Simulator::Now();
    if (payload > 0)
    {
        PendingData& pending = m_pending[{src.Get(), tcp.GetSourcePort(), dst.Get(), tcp.GetDestinationPort()}];
        const uint32_t end = tcp.GetSequenceNumber().GetValue() + payload;
        if (pending.any && !(SequenceNumber32(end) > SequenceNumber32(pending.highestEnd)))
        {
            pending.segments.clear();
        }
        else
        {
            pending.segments.emplace_back(end, now);
            pending.any = true;
            pending.highestEnd = end;
            if (pending.segments.size() > 4096)
            {
                pending.segments.pop_front();
            }
        }
    }
    if (!(tcp.GetFlags() & TcpHeader::ACK))
    {
        return;
    }
    const auto it = m_pending.find({dst.Get(), tcp.GetDestinationPort(), src.Get(), tcp.GetSourcePort()});
    if (it == m_pending.end())
    {
        return;
    }
    auto& segments = it->second.segments;
    const SequenceNumber32 ack = tcp.GetAckNumber();
    bool covered = false;
    Time sent;
    while (!segments.empty() && !(SequenceNumber32(segments.front().first) > ack))
    {
        sent = segments.front().second;
        covered = true;
        segments.pop_front();
    }
    if (!covered)
    {
        return;
    }
    const double ms = Ms(now - sent);
    if (fromClient != m_clientByIp.end())
    {
        ClientBin& b = m_bin[fromClient->second]; // the client acknowledged downlink data
        b.rttLanMin = std::min(b.rttLanMin, ms);
        ++b.rttLanN;
    }
    else
    {
        ClientBin& b = m_bin[toClient->second]; // the server acknowledged uplink data
        b.rttWanMin = std::min(b.rttWanMin, ms);
        ++b.rttWanN;
    }
}

} // namespace ns3
