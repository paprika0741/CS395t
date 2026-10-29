/*
 * One home client: presence (arrive/leave the network), association, and a latent
 * semi-Markov activity process that opens the traffic sessions of each activity.
 */

#ifndef HOME_WIFI_HOME_CLIENT_H
#define HOME_WIFI_HOME_CLIENT_H

#include "home-config.h"
#include "home-traffic.h"

#include "ns3/event-id.h"
#include "ns3/ipv4-address.h"
#include "ns3/mac48-address.h"
#include "ns3/object.h"
#include "ns3/random-variable-stream.h"

#include <optional>
#include <ostream>
#include <vector>

namespace ns3
{

class Node;
class WifiMpdu;
class WifiNetDevice;

/** Ground truth and endpoint counters of one client, read by the AP observer every bin. */
struct ClientState
{
    bool present{false};       ///< Radio on and in the home (truth).
    bool staAssociated{false}; ///< STA-side association state.
    Activity activity{Activity::Idle};
    uint64_t offeredDl{0};          ///< Cumulative bytes requested by downlink sources.
    uint64_t offeredUl{0};          ///< Cumulative bytes requested by uplink sources.
    uint64_t tcpRetransmissions{0}; ///< Cumulative retransmissions of this client's TCP senders.
};

/** TCP sender state across a client's open connections, at one instant. */
struct TcpSnapshot
{
    double srttMs;     ///< Mean smoothed RTT over connections with a sample; NaN if none.
    double cwndBytes;  ///< Sum of congestion windows; 0 if none.
    uint32_t flows;    ///< Connected TCP senders.
};

class HomeClient : public Object
{
  public:
    struct Endpoints
    {
        Ptr<Node> sta;
        Ptr<Node> server;
        Ptr<WifiNetDevice> device;
        Ipv4Address staAddr;
        Ipv4Address serverAddr;
        Mac48Address apAddr;
    };

    static TypeId GetTypeId();

    void Setup(const HomeConfig& cfg,
               uint32_t index,
               DeviceType type,
               const Endpoints& endpoints,
               std::ostream* events,
               int64_t stream);
    /** Begin at time zero, either present (radio on) or absent until a first arrival. */
    void Start(bool present);

    const ClientState& GetState() const;
    TcpSnapshot GetTcp() const;
    DeviceType GetDeviceType() const;
    bool Churns() const;

  private:
    void Arrive();
    void Depart();
    void PowerOff();
    void Associated(Mac48Address bssid);
    void Disassociated(Mac48Address bssid);

    void NextActivity(std::optional<Activity> ended);
    void BeginActivity(Activity activity);
    void EndActivity();

    void RequestPage(uint32_t session);
    void RequestSegment(uint32_t session);
    void SegmentDone(uint32_t session);

    Ptr<TcpObjectSource> OpenTcp(bool downlink);
    void OpenUdp(bool downlink, const UdpFrameSource::Shape& shape);
    UdpFrameSource::Shape Frames(double rateMbps, double fps, double sigma) const;
    void Log(const char* event, const std::string& value);

    HomeConfig m_cfg;
    uint32_t m_index{0};
    DeviceType m_type{DeviceType::Phone};
    Endpoints m_ep;
    std::ostream* m_events{nullptr};
    ClientState m_state;
    bool m_churns{false};
    bool m_running{false}; ///< Activity process started since the last arrival.

    Ptr<UniformRandomVariable> m_uniform;
    Ptr<ExponentialRandomVariable> m_exp;
    Ptr<NormalRandomVariable> m_normal;

    uint32_t m_session{0}; ///< Incremented per activity; stale session callbacks are ignored.
    std::vector<Ptr<TcpObjectSource>> m_tcp;
    std::vector<Ptr<UdpFrameSource>> m_udp;
    std::vector<Ptr<UdpFrameSource>> m_keepalive;
    /** Closed sources stay alive: their sockets may still call back after Close. */
    std::vector<Ptr<Object>> m_closed;
    EventId m_activityEnd;
    EventId m_sessionEvent;
    EventId m_presenceEvent;
    /** Disassociation frame of the last departure; dropped at power-off if never sent. */
    Ptr<WifiMpdu> m_disassoc;

    // Video playback model of the current session.
    double m_videoSegmentBytes{0.0};
    double m_videoBufferS{0.0};
    Time m_videoClock;
    bool m_videoPlaying{false};
};

} // namespace ns3

#endif /* HOME_WIFI_HOME_CLIENT_H */
