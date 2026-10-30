#include "ap-observer.h"

#include "ns3/ap-wifi-mac.h"
#include "ns3/qos-utils.h"
#include "ns3/queue-disc.h"
#include "ns3/simulator.h"
#include "ns3/wifi-mac-queue.h"
#include "ns3/wifi-mpdu.h"
#include "ns3/wifi-net-device.h"
#include "ns3/wifi-phy-state-helper.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(ApObserver);

namespace
{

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

    m_apPhy->TraceConnectWithoutContext("PhyTxPsduBegin", MakeCallback(&ApObserver::TxPsdu, this));
    m_apPhy->GetState()->TraceConnectWithoutContext("RxOutcome",
                                                    MakeCallback(&ApObserver::RxOutcome, this));
    m_apPhy->GetState()->TraceConnectWithoutContext("State", MakeCallback(&ApObserver::PhyState, this));
    m_apMac->TraceConnectWithoutContext("AckedMpdu", MakeCallback(&ApObserver::Acked, this));
    m_apMac->TraceConnectWithoutContext("NAckedMpdu", MakeCallback(&ApObserver::Nacked, this));
    m_apMac->TraceConnectWithoutContext("DroppedMpdu", MakeCallback(&ApObserver::Dropped, this));
    m_apMac->TraceConnectWithoutContext("MpduResponseTimeout",
                                        MakeCallback(&ApObserver::MpduTimeout, this));
    m_apMac->TraceConnectWithoutContext("PsduResponseTimeout",
                                        MakeCallback(&ApObserver::PsduTimeout, this));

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
                   "dl_dropped_mpdus,dl_mac_delay_ms,ap_queue_bytes,ap_queue_pkts,ap_associated,dl_acked_mpdus\n";
    m_apCsv.open(directory + "/ap-bins.csv");
    NS_ABORT_MSG_IF(!m_apCsv, "cannot open " << directory << "/ap-bins.csv");
    m_apCsv << "time_s,present_clients,active_clients,neighbors_on,waveform_on,"
               "associated_clients,transmitting_clients,idle_frac,cca_busy_frac,rx_frac,tx_frac,"
               "obss_airtime_ms,obss_ppdus,rx_failed_ppdus,bcast_airtime_ms,"
               "qdisc_bytes,qdisc_pkts,qdisc_drops\n";
}

/** Discard everything observed before start and write a row at the end of every bin. */
void
ApObserver::Start(Time start)
{
    m_start = start;
    m_stateCredited = start;
    Simulator::Schedule(start, [this]() {
        m_bin.assign(m_bin.size(), ClientBin{});
        m_obssAirtime = m_bcastAirtime = Time();
        m_obssPpdus = m_rxFailedPpdus = 0;
        for (const auto& [id, s] : m_in.monitor->GetFlowStats())
        {
            m_flows[id] = {s.rxBytes, s.rxPackets, s.lostPackets, s.delaySum};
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

/** Downlink PPDU from the AP: airtime to its receiver, and MCS/retries of data MPDUs. */
void
ApObserver::TxPsdu(WifiConstPsduMap psduMap, WifiTxVector txVector, double txPowerW)
{
    if (psduMap.size() != 1)
    {
        return; // no MU scheduler is installed, so every PPDU is single-user
    }
    const Ptr<const WifiPsdu> psdu = psduMap.begin()->second;
    const Time airtime = WifiPhy::CalculateTxDuration(psduMap, txVector, m_apPhy->GetPhyBand());
    const int c = ClientOf(psdu->GetAddr1());
    if (c < 0)
    {
        if (psdu->GetAddr1().IsGroup())
        {
            m_bcastAirtime += airtime;
        }
        return;
    }
    ClientBin& b = m_bin[c];
    ++b.dlPpdus;
    b.dlAirtime += airtime;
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
    const WifiMode mode = txVector.GetMode();
    if (data && mode.GetModulationClass() >= WIFI_MOD_CLASS_HT)
    {
        ++b.dlDataPpdus;
        b.dlMcsSum += mode.GetMcsValue();
        b.dlRateSum += mode.GetDataRate(txVector) / 1e6;
    }
}

/**
 * PPDU received by the AP. Frames from a client give its uplink signal, airtime and MPDU
 * counts (including Block Acks, so downlink-only clients still have RSSI samples). Frames
 * neither from a client nor addressed to the AP belong to another BSS.
 */
void
ApObserver::RxOutcome(Ptr<const WifiPpdu> ppdu,
                      RxSignalInfo signal,
                      const WifiTxVector& txVector,
                      const std::vector<bool>& statusPerMpdu)
{
    if (std::find(statusPerMpdu.begin(), statusPerMpdu.end(), true) == statusPerMpdu.end())
    {
        ++m_rxFailedPpdus; // undecodable: the AP cannot tell who sent it
        return;
    }
    const Ptr<const WifiPsdu> psdu = ppdu->GetPsdu();
    const Time airtime = ppdu->GetTxDuration();
    const int c = ClientOf(psdu->GetAddr2());
    if (c < 0)
    {
        if (psdu->GetAddr1() != m_apMac->GetAddress())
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
    const WifiMode mode = txVector.GetMode();
    if (data && mode.GetModulationClass() >= WIFI_MOD_CLASS_HT)
    {
        ++b.ulDataPpdus;
        b.ulMcsSum += mode.GetMcsValue();
        b.ulRateSum += mode.GetDataRate(txVector) / 1e6;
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
    const Time end = start + duration;
    m_stateLoggedEnd = std::max(m_stateLoggedEnd, end);
    AddStateTime(std::max(start, m_stateCredited), end, state);
}

void
ApObserver::AddStateTime(Time from, Time to, WifiPhyState state)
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
        m_stateTime[bin][column] += piece;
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

    // Credit the time since the last logged PHY period. Every transition except a CCA_BUSY
    // period running out is logged, so that tail is CCA_BUSY up to the CCA end, then the
    // current state.
    if (m_stateLoggedEnd < now)
    {
        const Ptr<WifiPhyStateHelper> helper = m_apPhy->GetState();
        const WifiPhyState current = helper->GetState();
        const Time from = std::max(m_stateLoggedEnd, m_stateCredited);
        const Time split = current == WifiPhyState::IDLE
                               ? std::clamp(helper->GetLastTime({WifiPhyState::CCA_BUSY}), from, now)
                               : from;
        AddStateTime(from, split, WifiPhyState::CCA_BUSY);
        AddStateTime(split, now, current);
        m_stateCredited = now;
    }
    std::array<Time, 4> states{};
    if (const auto it = m_stateTime.find(bin); it != m_stateTime.end())
    {
        states = it->second;
    }
    m_stateTime.erase(m_stateTime.begin(), m_stateTime.upper_bound(bin));

    struct EndToEnd
    {
        uint64_t bytes[2]{}, packets[2]{}, lost[2]{};
        double delayMs[2]{};
    };
    std::vector<EndToEnd> e2e(n);
    m_in.monitor->CheckForLostPackets();
    for (const auto& [id, s] : m_in.monitor->GetFlowStats())
    {
        FlowSnapshot& prev = m_flows[id];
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
            e.lost[d] += s.lostPackets - prev.lostPackets;
            e.delayMs[d] += Ms(s.delaySum - prev.delaySum);
        }
        prev = {s.rxBytes, s.rxPackets, s.lostPackets, s.delaySum};
    }

    uint32_t present = 0;
    uint32_t active = 0;
    uint32_t associated = 0;
    uint32_t transmitting = 0;
    for (std::size_t c = 0; c < n; ++c)
    {
        const ClientState& st = m_in.clients[c]->GetState();
        const TcpSnapshot tcp = m_in.clients[c]->GetTcp();
        const ClientBin& b = m_bin[c];
        const EndToEnd& e = e2e[c];
        const Mac48Address mac = m_in.clientDevices[c]->GetMac()->GetAddress();
        const bool apAssociated = m_apMac->IsAssociated(mac).has_value();
        uint64_t queueBytes = 0;
        uint64_t queuePackets = 0;
        for (uint8_t tid = 0; tid < 8; ++tid)
        {
            const WifiContainerQueueId queue(WIFI_QOSDATA_QUEUE, WifiRcvAddr::UNICAST, mac, std::nullopt, tid);
            const Ptr<WifiMacQueue> acQueue = m_apMac->GetTxopQueue(QosUtilsMapTidToAc(tid));
            queueBytes += acQueue->GetNBytes(queue);
            queuePackets += acQueue->GetNPackets(queue);
        }
        present += st.present;
        active += st.present && st.activity != Activity::Idle;
        associated += apAssociated;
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
                    << queuePackets << ',' << apAssociated << ',' << b.dlAckedMpdus << '\n';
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
    const double span = m_interval.GetSeconds();
    m_apCsv << t << ',' << present << ',' << active << ',' << neighborsOn << ','
            << (m_in.waveform && m_in.waveform->IsOn()) << ',' << associated << ',' << transmitting
            << ',' << states[0].GetSeconds() / span << ',' << states[1].GetSeconds() / span << ','
            << states[3].GetSeconds() / span << ',' << states[2].GetSeconds() / span << ','
            << Ms(m_obssAirtime) << ',' << m_obssPpdus << ',' << m_rxFailedPpdus << ','
            << Ms(m_bcastAirtime) << ',' << qdiscBytes << ',' << qdiscPackets << ','
            << qdiscDrops - m_prevQdiscDrops << '\n';
    m_prevQdiscDrops = qdiscDrops;

    m_bin.assign(n, ClientBin{});
    m_obssAirtime = m_bcastAirtime = Time();
    m_obssPpdus = m_rxFailedPpdus = 0;
    ++m_bins;
    Simulator::Schedule(m_interval, &ApObserver::Sample, this);
}

} // namespace ns3
