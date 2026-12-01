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

#include <deque>
#include <map>
#include <optional>
#include <ostream>
#include <string>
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

    // Multi-connection browsing (Activity::Browse).
    void RequestBrowsePage(uint32_t session);
    /** Fetch bytes on one of the page's connections: an idle open one when reuse is allowed,
     * otherwise a new one. Completion counts down the page's outstanding fetches. */
    void BrowseFetch(uint32_t session, uint64_t bytes, bool reuse, std::function<void()> then);
    /** Close one browsing connection after its idle timeout. */
    void CloseBrowseConn(uint32_t id);
    void BrowseBeacon(uint32_t session);

    /** A connected TCP source not tracked as an activity session (the caller keeps it). */
    Ptr<TcpObjectSource> NewTcp(bool downlink);
    Ptr<TcpObjectSource> OpenTcp(bool downlink);
    Ptr<UdpFrameSource> OpenUdp(bool downlink, const UdpFrameSource::Shape& shape);
    /** A call stream: adaptive (own receiver, rate follows its reports) unless traffic.call.adaptive
     * is false, then plain UDP. */
    void OpenCall(bool downlink, const UdpFrameSource::Shape& shape);
    UdpFrameSource::Shape Frames(double rateMbps, double fps, double sigma) const;
    /** Replay shape of trace <traceDir>/<name>.csv, sped up by the load scale. */
    UdpFrameSource::Shape Replay(const std::string& name) const;
    /** One name from a comma-separated list, uniformly. */
    std::string Pick(const std::string& list);
    /** Rung of the recorded ladder for the next segment (rate-based adaptation). */
    std::size_t ChooseRung() const;
    void Log(const char* event, const std::string& value);
    /** Three fresh RNG streams for the next UDP source of this client. */
    int64_t NextUdpStream();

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
    int64_t m_stream{0};          ///< Base stream of this client (see Setup).
    uint64_t m_udpSources{0};     ///< UDP sources opened so far; each gets its own streams.

    uint32_t m_session{0}; ///< Incremented per activity; stale session callbacks are ignored.
    std::vector<Ptr<TcpObjectSource>> m_tcp;
    std::vector<Ptr<UdpFrameSource>> m_udp;
    std::vector<Ptr<FlowReceiver>> m_receivers; ///< Receivers of the current activity's adaptive streams.
    std::vector<Ptr<UdpFrameSource>> m_keepalive;
    /** Open browsing connections by id: idle ones wait for reuse until their idle timeout. */
    struct BrowseConn
    {
        Ptr<TcpObjectSource> tcp;
        bool busy{false};
        EventId idleClose;
    };
    std::map<uint32_t, BrowseConn> m_browse;
    uint32_t m_browseIds{0};
    uint32_t m_pageOutstanding{0}; ///< fetches of the current page still loading
    Ptr<TcpObjectSource> m_beacon; ///< uplink analytics connection of the browsing session
    EventId m_beaconEvent;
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
    // Recorded-ladder video (traffic.traceDir): title, next segment, rung and throughput samples.
    bool m_recordedVideo{false};
    std::size_t m_videoTitle{0};
    std::size_t m_videoSegment{0};
    std::size_t m_videoRung{0};
    Time m_segmentStart;
    uint64_t m_segmentBytes{0};
    std::deque<double> m_throughputBps;
    Time m_videoClock;
    bool m_videoPlaying{false};
};

} // namespace ns3

#endif /* HOME_WIFI_HOME_CLIENT_H */
