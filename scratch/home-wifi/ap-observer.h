/*
 * Regularly sampled traces of everything the home AP can observe, plus the
 * endpoint (end-to-end) view and ground-truth labels kept in separate columns.
 *
 *   client-bins.csv  one row per bin and client
 *   ap-bins.csv      one row per bin
 *
 * Column definitions are in README-home-wifi.md.
 */

#ifndef HOME_WIFI_AP_OBSERVER_H
#define HOME_WIFI_AP_OBSERVER_H

#include "home-channel.h"
#include "home-client.h"
#include "home-config.h"
#include "home-interference.h"

#include "ns3/flow-monitor.h"
#include "ns3/ipv4-address.h"
#include "ns3/ipv4-flow-classifier.h"
#include "ns3/mac48-address.h"
#include "ns3/nstime.h"
#include "ns3/object.h"
#include "ns3/queue-disc.h"
#include "ns3/wifi-mac.h"
#include "ns3/wifi-phy-state.h"
#include "ns3/wifi-phy.h"
#include "ns3/wifi-ppdu.h"
#include "ns3/wifi-psdu.h"

#include <array>
#include <fstream>
#include <map>
#include <vector>

namespace ns3
{

class ApWifiMac;
class WifiNetDevice;

class ApObserver : public Object
{
  public:
    struct Inputs
    {
        Ptr<WifiNetDevice> apDevice;
        std::vector<Ptr<WifiNetDevice>> clientDevices;
        std::vector<Ipv4Address> clientAddrs;
        std::vector<Ptr<HomeClient>> clients;
        std::vector<Ptr<ClientLinkDynamics>> links;
        Ptr<FlowMonitor> monitor;
        Ptr<Ipv4FlowClassifier> classifier;
        Ptr<QueueDisc> apQueueDisc; ///< Root queue disc above the AP's Wi-Fi device; may be null.
        std::vector<Ptr<NeighborLoad>> neighbors;
        Ptr<WaveformInterferer> waveform; ///< May be null.
    };

    static TypeId GetTypeId();

    void Setup(const HomeConfig& cfg, const Inputs& inputs, const std::string& directory);
    /** Begin the first bin at start; every bin is written when it ends. */
    void Start(Time start);
    /** Flush the traces and return the number of bins written. */
    uint64_t Finish();

  private:
    /** Per-client accumulators of one bin. */
    struct ClientBin
    {
        uint64_t ulPpdus{0}, dlPpdus{0};
        double ulRssiSum{0}, ulSnrSum{0};
        uint64_t ulDataPpdus{0}, dlDataPpdus{0};
        double ulMcsSum{0}, ulRateSum{0}, dlMcsSum{0}, dlRateSum{0};
        uint64_t ulMpdus{0}, ulRetries{0}, dlMpdus{0}, dlRetries{0};
        Time ulAirtime, dlAirtime;
        uint64_t dlAckedBytes{0}, dlAckedMpdus{0}, ulRxBytes{0};
        Time macDelaySum;
        uint64_t dlFailed{0}, dlDropped{0};
    };

    /** Cumulative FlowMonitor counters of one flow at the previous sample. */
    struct FlowSnapshot
    {
        uint64_t rxBytes{0}, rxPackets{0}, lostPackets{0};
        Time delaySum;
    };

    void TxPsdu(WifiConstPsduMap psduMap, WifiTxVector txVector, double txPowerW);
    void RxOutcome(Ptr<const WifiPpdu> ppdu,
                   RxSignalInfo signal,
                   const WifiTxVector& txVector,
                   const std::vector<bool>& statusPerMpdu);
    void PhyState(Time start, Time duration, WifiPhyState state);
    void Acked(Ptr<const WifiMpdu> mpdu);
    void Nacked(Ptr<const WifiMpdu> mpdu);
    void Dropped(WifiMacDropReason reason, Ptr<const WifiMpdu> mpdu);
    void MpduTimeout(uint8_t reason, Ptr<const WifiMpdu> mpdu, const WifiTxVector& txVector);
    void PsduTimeout(uint8_t reason, Ptr<const WifiPsdu> psdu, const WifiTxVector& txVector);

    /** Client index of a MAC address, or -1. */
    int ClientOf(const Mac48Address& address) const;
    /** Add [from, to) of one PHY state to the bins it overlaps. */
    void AddStateTime(Time from, Time to, WifiPhyState state);
    void Sample();

    HomeConfig m_cfg;
    Inputs m_in;
    Ptr<ApWifiMac> m_apMac;
    Ptr<WifiPhy> m_apPhy;
    std::map<Mac48Address, int> m_clientByMac;
    std::map<Ipv4Address, int> m_clientByIp;
    std::ofstream m_clientCsv;
    std::ofstream m_apCsv;

    Time m_start;
    Time m_interval;
    uint64_t m_bins{0};
    std::vector<ClientBin> m_bin;
    Time m_obssAirtime, m_bcastAirtime;
    uint64_t m_obssPpdus{0}, m_rxFailedPpdus{0};

    /** IDLE, CCA_BUSY, TX and RX time per bin index; other states are not reported. */
    std::map<int64_t, std::array<Time, 4>> m_stateTime;
    Time m_stateLoggedEnd; ///< End of the latest logged PHY state period.
    Time m_stateCredited;  ///< Time up to which the unlogged current state was already counted.

    std::map<FlowId, FlowSnapshot> m_flows;
    std::vector<uint64_t> m_prevOfferedDl, m_prevOfferedUl, m_prevRetx;
    uint64_t m_prevQdiscDrops{0};
};

} // namespace ns3

#endif /* HOME_WIFI_AP_OBSERVER_H */
