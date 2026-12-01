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
#include "ns3/ipv4-header.h"
#include "ns3/node.h"
#include "ns3/packet.h"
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
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <tuple>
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
        Ptr<WifiNetDevice> apDevice24; ///< 2.4 GHz radio of a dual-band AP; may be null.
        Ptr<Node> apNode;              ///< For passive TCP RTT on forwarded packets; may be null.
        std::vector<Ptr<WifiNetDevice>> clientDevices;
        std::vector<bool> clientBand24; ///< Client is served by the 2.4 GHz radio.
        std::vector<Ipv4Address> clientAddrs;
        std::vector<Ptr<HomeClient>> clients;
        std::vector<Ptr<ClientLinkDynamics>> links;
        Ptr<FlowMonitor> monitor;
        Ptr<Ipv4FlowClassifier> classifier;
        Ptr<QueueDisc> apQueueDisc; ///< Root queue disc above the AP's Wi-Fi device; may be null.
        Ptr<QueueDisc> apQueueDisc24; ///< Same for the 2.4 GHz radio; may be null.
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
        /** Lowest passive TCP RTT sample of the bin (ms): AP-client, AP-server. The minimum
         * drops samples held up by the receiver's delayed-ACK timer (up to 200 ms). */
        double rttLanMin{std::numeric_limits<double>::infinity()};
        double rttWanMin{std::numeric_limits<double>::infinity()};
        uint64_t rttLanN{0}, rttWanN{0};
        uint64_t newFlows{0}; ///< connection-tracking entries created in the bin
    };

    /**
     * One connection-tracking entry, as a home router's NAT keeps it (Linux nf_conntrack): a
     * client's TCP connection from its SYN until a FIN or RST, or a UDP flow until it has been
     * idle for the UDP timeout. Keyed by protocol and the client and remote address and port.
     */
    using ConnKey = std::tuple<uint8_t, uint32_t, uint16_t, uint32_t, uint16_t>;
    struct Conn
    {
        int client{-1};
        Time last;            ///< last packet in either direction
        bool firstUp{false};  ///< direction of the first packet (from the client)
        bool replied{false};  ///< a packet was seen in each direction (UDP stream timeout)
        uint64_t lastBin{0};  ///< bin of the last packet
    };

    /** PHY state accounting of one AP radio. */
    struct Radio
    {
        Ptr<WifiPhy> phy;
        Ptr<ApWifiMac> mac;
        /** IDLE, CCA_BUSY, TX and RX time per bin index; other states are not reported. */
        std::map<int64_t, std::array<Time, 4>> stateTime;
        Time loggedEnd; ///< End of the latest logged PHY state period.
        Time credited;  ///< Time up to which the unlogged current state was already counted.
    };

    /** One direction of a TCP connection forwarded by the AP. */
    using FlowKey = std::tuple<uint32_t, uint16_t, uint32_t, uint16_t>;
    /** Data segments awaiting their ACK: end sequence number and forwarding time. */
    struct PendingData
    {
        std::deque<std::pair<uint32_t, Time>> segments;
        bool any{false};
        uint32_t highestEnd{0};
    };

    /** Cumulative FlowMonitor counters of one flow at the previous sample. */
    struct FlowSnapshot
    {
        uint64_t rxBytes{0}, rxPackets{0}, lostPackets{0}, droppedPackets{0};
        Time delaySum;
    };

    void TxPsdu(WifiConstPsduMap psduMap, WifiTxVector txVector, double txPowerW);
    void RxOutcome(Ptr<const WifiPpdu> ppdu,
                   RxSignalInfo signal,
                   const WifiTxVector& txVector,
                   const std::vector<bool>& statusPerMpdu);
    void PhyState(Time start, Time duration, WifiPhyState state);
    void PhyState24(Time start, Time duration, WifiPhyState state);
    void Forwarded(const Ipv4Header& header, Ptr<const Packet> packet, uint32_t interface);
    /** Update the connection table with one forwarded packet. */
    void TrackConnection(const Ipv4Header& header, Ptr<const Packet> packet);
    /** Drop expired entries; count each client's TCP and UDP entries and those active this bin. */
    void ConnectionCounts(std::vector<std::array<uint64_t, 3>>& counts);
    void Acked(Ptr<const WifiMpdu> mpdu);
    void Nacked(Ptr<const WifiMpdu> mpdu);
    void Dropped(WifiMacDropReason reason, Ptr<const WifiMpdu> mpdu);
    void MpduTimeout(uint8_t reason, Ptr<const WifiMpdu> mpdu, const WifiTxVector& txVector);
    void PsduTimeout(uint8_t reason, Ptr<const WifiPsdu> psdu, const WifiTxVector& txVector);

    /** Client index of a MAC address, or -1. */
    int ClientOf(const Mac48Address& address) const;
    /** Add [from, to) of one PHY state of a radio to the bins it overlaps. */
    void AddStateTime(Radio& radio, Time from, Time to, WifiPhyState state);
    /** Credit the radio's unlogged current state up to now; return this bin's state times. */
    std::array<Time, 4> CloseBin(Radio& radio, int64_t bin, Time now);
    /** AP MAC of the radio serving client c. */
    Ptr<ApWifiMac> MacOf(std::size_t c) const;
    void Sample();

    HomeConfig m_cfg;
    Inputs m_in;
    Ptr<ApWifiMac> m_apMac;
    Ptr<WifiPhy> m_apPhy;
    std::array<Radio, 2> m_radio; ///< main radio, 2.4 GHz radio (phy null when single-band)
    std::map<FlowKey, PendingData> m_pending;
    std::map<ConnKey, Conn> m_conns;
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

    std::map<FlowId, FlowSnapshot> m_flows;
    std::vector<uint64_t> m_prevOfferedDl, m_prevOfferedUl, m_prevRetx;
    uint64_t m_prevQdiscDrops{0};
    uint64_t m_prevQdiscDrops24{0};
};

} // namespace ns3

#endif /* HOME_WIFI_AP_OBSERVER_H */
