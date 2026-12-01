#include "home-client.h"

#include "ns3/double.h"
#include "ns3/inet-socket-address.h"
#include "ns3/node.h"
#include "ns3/packet.h"
#include "ns3/qos-txop.h"
#include "ns3/simulator.h"
#include "ns3/sta-wifi-mac.h"
#include "ns3/wifi-mac-queue.h"
#include "ns3/wifi-mpdu.h"
#include "ns3/wifi-net-device.h"
#include "ns3/wifi-phy.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(HomeClient);

namespace
{
/** Delay between queueing the Disassociation frame and switching the radio off. */
const Time kPowerOffDelay = MilliSeconds(100);
} // namespace

TypeId
HomeClient::GetTypeId()
{
    static TypeId tid = TypeId("ns3::HomeClient").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

/** Store the run config and endpoints, create random streams and follow STA association. */
namespace
{
/** One rendition of a recorded DASH title: height, declared bitrate and segment sizes. */
struct Rendition
{
    uint32_t height{0};
    double bps{0.0};
    std::vector<uint64_t> bytes;
};

/** Titles of <dir>/video-segments.csv (scripts/home-wifi/workloads/video_segments.py), each a
 * ladder sorted by bitrate; cached per directory. */
const std::vector<std::vector<Rendition>>&
VideoLibrary(const std::string& dir)
{
    static std::map<std::string, std::vector<std::vector<Rendition>>> cache;
    if (const auto it = cache.find(dir); it != cache.end())
    {
        return it->second;
    }
    const std::string path = dir + "/video-segments.csv";
    std::ifstream in(path);
    NS_ABORT_MSG_IF(!in, "cannot open " << path);
    std::string line;
    std::getline(in, line);
    if (!line.empty() && line.back() == '\r')
    {
        line.pop_back();
    }
    NS_ABORT_MSG_IF(line != "title,rung,width,height,declared_bps,segment,bytes", path << ": unexpected header");
    std::map<std::string, std::map<uint32_t, Rendition>> titles;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        std::vector<std::string> f;
        std::stringstream row(line);
        for (std::string cell; std::getline(row, cell, ',');)
        {
            f.push_back(cell);
        }
        NS_ABORT_MSG_IF(f.size() != 7, path << ": bad row '" << line << "'");
        Rendition& r = titles[f[0]][static_cast<uint32_t>(std::stoul(f[1]))];
        r.height = static_cast<uint32_t>(std::stoul(f[3]));
        r.bps = std::stod(f[4]);
        r.bytes.push_back(std::stoull(f[6]));
    }
    auto& library = cache[dir];
    for (auto& [title, rungs] : titles)
    {
        std::vector<Rendition> ladder;
        for (auto& [rung, rendition] : rungs)
        {
            ladder.push_back(rendition);
        }
        std::sort(ladder.begin(), ladder.end(), [](const auto& a, const auto& b) { return a.bps < b.bps; });
        library.push_back(ladder);
    }
    NS_ABORT_MSG_IF(library.empty(), path << ": no titles");
    return library;
}
} // namespace

void
HomeClient::Setup(const HomeConfig& cfg,
                  uint32_t index,
                  DeviceType type,
                  const Endpoints& endpoints,
                  std::ostream* events,
                  int64_t stream)
{
    m_cfg = cfg;
    m_index = index;
    m_type = type;
    m_ep = endpoints;
    m_events = events;
    m_churns = cfg.churnEnabled && cfg.devices[static_cast<std::size_t>(type)].churn;
    m_stream = stream;
    m_uniform = CreateObject<UniformRandomVariable>();
    m_uniform->SetStream(stream);
    m_exp = CreateObject<ExponentialRandomVariable>();
    m_exp->SetStream(stream + 1);
    m_normal = CreateObject<NormalRandomVariable>();
    m_normal->SetStream(stream + 2);

    auto mac = DynamicCast<StaWifiMac>(m_ep.device->GetMac());
    mac->TraceConnectWithoutContext("Assoc", MakeCallback(&HomeClient::Associated, this));
    mac->TraceConnectWithoutContext("DeAssoc", MakeCallback(&HomeClient::Disassociated, this));
}

void
HomeClient::Start(bool present)
{
    if (present)
    {
        m_state.present = true;
        Log("arrive", "initial");
        if (m_churns)
        {
            m_presenceEvent =
                Simulator::Schedule(Seconds(m_exp->GetValue(m_cfg.meanPresentS, 0)), &HomeClient::Depart, this);
        }
        return;
    }
    // After the node's own initialization at t=0, so the PHY exists before it is turned off.
    Simulator::Schedule(MilliSeconds(1), &HomeClient::PowerOff, this);
    const double away = std::max(m_cfg.minAbsentS, m_exp->GetValue(m_cfg.meanAbsentS, 0));
    m_presenceEvent = Simulator::Schedule(Seconds(away), &HomeClient::Arrive, this);
}

const ClientState&
HomeClient::GetState() const
{
    return m_state;
}

/** Average SRTT over connected TCP senders that have a sample, and their total cwnd. */
TcpSnapshot
HomeClient::GetTcp() const
{
    double srttSum = 0.0;
    uint32_t srttCount = 0;
    TcpSnapshot s{std::numeric_limits<double>::quiet_NaN(), 0.0, 0};
    std::vector<Ptr<TcpObjectSource>> sources(m_tcp);
    for (const auto& [id, conn] : m_browse)
    {
        sources.push_back(conn.tcp);
    }
    for (const auto& tcp : sources)
    {
        if (!tcp->IsConnected())
        {
            continue;
        }
        ++s.flows;
        s.cwndBytes += tcp->GetCwnd();
        if (tcp->GetSrtt().IsStrictlyPositive())
        {
            srttSum += tcp->GetSrtt().GetSeconds() * 1e3;
            ++srttCount;
        }
    }
    if (srttCount > 0)
    {
        s.srttMs = srttSum / srttCount;
    }
    return s;
}

DeviceType
HomeClient::GetDeviceType() const
{
    return m_type;
}

bool
HomeClient::Churns() const
{
    return m_churns;
}

/** Turn the radio back on; traffic resumes once the STA has associated again. */
void
HomeClient::Arrive()
{
    m_state.present = true;
    Log("arrive", "");
    m_ep.device->GetPhy()->ResumeFromOff();
    m_presenceEvent =
        Simulator::Schedule(Seconds(m_exp->GetValue(m_cfg.meanPresentS, 0)), &HomeClient::Depart, this);
}

/**
 * Leave gracefully: close every session, send a Disassociation frame so the AP updates its
 * station list (ns-3 STAs never send one), then switch the radio off.
 */
void
HomeClient::Depart()
{
    Log("depart", "");
    EndActivity();
    for (auto& source : m_keepalive)
    {
        source->Stop();
        m_closed.push_back(source);
    }
    m_keepalive.clear();
    m_running = false;
    m_state.present = false;
    if (m_state.staAssociated)
    {
        auto mac = DynamicCast<StaWifiMac>(m_ep.device->GetMac());
        WifiMacHeader hdr;
        hdr.SetType(WIFI_MAC_MGT_DISASSOCIATION);
        hdr.SetAddr1(m_ep.apAddr);
        hdr.SetAddr2(mac->GetAddress());
        hdr.SetAddr3(m_ep.apAddr);
        hdr.SetDsNotFrom();
        hdr.SetDsNotTo();
        // The 2-byte body is the reason code (leaving the BSS); the AP does not parse it.
        m_disassoc = Create<WifiMpdu>(Create<Packet>(2), hdr);
        mac->GetQosTxop(AC_VO)->Queue(m_disassoc);
    }
    Simulator::Schedule(kPowerOffDelay, &HomeClient::PowerOff, this);
    const double away = std::max(m_cfg.minAbsentS, m_exp->GetValue(m_cfg.meanAbsentS, 0));
    m_presenceEvent = Simulator::Schedule(Seconds(away), &HomeClient::Arrive, this);
}

/** Switch the radio off. A Disassociation frame that never got the medium is discarded, as if
 * the device left without the AP hearing it; otherwise it would be sent after the next
 * association and break it.
 */
void
HomeClient::PowerOff()
{
    if (m_disassoc && m_disassoc->IsQueued() && !m_disassoc->IsInFlight())
    {
        auto mac = DynamicCast<StaWifiMac>(m_ep.device->GetMac());
        mac->GetTxopQueue(AC_VO)->Remove(m_disassoc);
        Log("disassoc-unsent", "");
    }
    m_disassoc = nullptr;
    m_ep.device->GetPhy()->SetOffMode();
}

/** Start keepalives and the activity process on the first association after an arrival. */
void
HomeClient::Associated(Mac48Address bssid)
{
    m_state.staAssociated = true;
    Log("associate", "");
    if (!m_state.present || m_running)
    {
        return;
    }
    m_running = true;
    UdpFrameSource::Shape keepalive;
    keepalive.intervalS = m_cfg.traffic.keepaliveMeanS;
    keepalive.poisson = true;
    keepalive.frameBytes = m_cfg.traffic.keepaliveBytes;
    for (bool downlink : {true, false})
    {
        auto source = CreateObject<UdpFrameSource>();
        const auto peer = downlink ? m_ep.staAddr : m_ep.serverAddr;
        source->Start(downlink ? m_ep.server : m_ep.sta,
                      InetSocketAddress(peer, kUdpSinkPort),
                      keepalive,
                      downlink ? &m_state.offeredDl : &m_state.offeredUl,
                      NextUdpStream());
        m_keepalive.push_back(source);
    }
    NextActivity(std::nullopt);
}

void
HomeClient::Disassociated(Mac48Address bssid)
{
    m_state.staAssociated = false;
    Log("disassociate", "");
}

/** Draw the next activity from the device weights. The activity that just ended is excluded
 * whenever the device has an alternative, so dwell times alone decide durations.
 */
void
HomeClient::NextActivity(std::optional<Activity> ended)
{
    auto weights = m_cfg.devices[static_cast<std::size_t>(m_type)].weights;
    if (!ended)
    {
        // First activity after an arrival: draw from the long-run time share instead of the
        // jump weights, so runs start in the stationary state rather than with every client
        // beginning a fresh session at t = 0. With "never repeat the ended activity", the
        // embedded chain visits activity i in proportion to w_i (S - w_i); its time share
        // also scales with the mean dwell d_i. Dwell is exponential, hence memoryless, so a
        // fresh dwell is the correct residual time.
        const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
        auto share = weights;
        double sum = 0.0;
        for (std::size_t a = 0; a < kActivityCount; ++a)
        {
            share[a] = weights[a] * (total - weights[a]) * m_cfg.meanDwellS[a];
            sum += share[a];
        }
        if (sum > 0.0 && std::isfinite(sum))
        {
            weights = share;
        }
    }
    if (ended)
    {
        auto others = weights;
        others[static_cast<std::size_t>(*ended)] = 0.0;
        if (std::accumulate(others.begin(), others.end(), 0.0) > 0.0)
        {
            weights = others;
        }
    }
    double draw = m_uniform->GetValue(0.0, std::accumulate(weights.begin(), weights.end(), 0.0));
    std::size_t next = 0;
    for (std::size_t a = 0; a < kActivityCount; ++a)
    {
        if (weights[a] <= 0.0)
        {
            continue;
        }
        next = a; // the last positive weight absorbs rounding at the top of the range
        if (draw < weights[a])
        {
            break;
        }
        draw -= weights[a];
    }
    BeginActivity(static_cast<Activity>(next));
}

/** Open the sessions of one activity and schedule its end after an exponential dwell. */
void
HomeClient::BeginActivity(Activity activity)
{
    const uint32_t session = ++m_session;
    m_state.activity = activity;
    Log("activity", ActivityToString(activity));
    const double dwell =
        m_exp->GetValue(m_cfg.meanDwellS[static_cast<std::size_t>(activity)] * m_cfg.activityTimeScale, 0);
    m_activityEnd = Simulator::Schedule(Seconds(dwell), [this, activity]() {
        EndActivity();
        NextActivity(activity);
    });

    const TrafficConfig& t = m_cfg.traffic;
    const double load = m_cfg.loadScale;
    switch (activity)
    {
    case Activity::Idle:
        break;
    case Activity::Web:
        OpenTcp(true);
        RequestPage(session);
        break;
    case Activity::Video: {
        m_videoBufferS = 0.0;
        m_videoPlaying = false;
        m_recordedVideo = !t.traceDir.empty();
        if (m_recordedVideo)
        {
            // A real title from a random point, its rung chosen per segment from throughput.
            const auto& library = VideoLibrary(t.traceDir);
            m_videoTitle = std::min<std::size_t>(library.size() - 1,
                                                 static_cast<std::size_t>(m_uniform->GetValue() * library.size()));
            m_videoSegment = static_cast<std::size_t>(m_uniform->GetValue() *
                                                      library[m_videoTitle].front().bytes.size());
            m_throughputBps.clear();
            m_videoRung = std::numeric_limits<std::size_t>::max();
            OpenTcp(true);
            RequestSegment(session);
            break;
        }
        const double lo = std::log(t.videoMinMbps);
        const double hi = std::log(t.videoMaxMbps);
        const double mbps = std::exp(m_uniform->GetValue(lo, std::max(lo, hi))) * load;
        m_videoSegmentBytes = mbps * 1e6 / 8.0 * t.videoSegmentS;
        m_videoBufferS = 0.0;
        m_videoPlaying = false;
        OpenTcp(true);
        RequestSegment(session);
        Log("video-bitrate-mbps", std::to_string(mbps));
        break;
    }
    case Activity::Call:
        if (!t.traceDir.empty() && !t.callApps.empty())
        {
            const std::string app = Pick(t.callApps);
            Log("call-app", app);
            OpenCall(true, Replay("call-" + app + "-dl"));
            OpenCall(false, Replay("call-" + app + "-ul"));
            break;
        }
        OpenCall(true, Frames(t.callRateMbps * load, t.callFps, 0.3));
        OpenCall(false, Frames(t.callRateMbps * load, t.callFps, 0.3));
        break;
    case Activity::Gaming: {
        UdpFrameSource::Shape tick;
        tick.intervalS = 1.0 / t.gamingHz;
        tick.sigma = 0.2;
        tick.frameBytes = t.gamingDlBytes;
        OpenUdp(true, tick);
        tick.frameBytes = t.gamingUlBytes;
        tick.intervalS = 1.0 / t.gamingUlHz;
        OpenUdp(false, tick);
        break;
    }
    case Activity::Download:
        OpenTcp(true)->SetBulk();
        break;
    case Activity::Upload:
        OpenTcp(false)->SetBulk();
        break;
    case Activity::Camera:
        if (!t.traceDir.empty() && !t.cameraTraces.empty())
        {
            const std::string camera = Pick(t.cameraTraces);
            Log("camera-trace", camera);
            if (t.cameraTcp)
            {
                // The recorded cameras upload over TCP/TLS: replay their bytes through TCP.
                OpenTcp(false)->ReplayTrace(LoadTrace(t.traceDir + "/camera-" + camera + "-ul.csv"),
                                            load,
                                            NextUdpStream());
                break;
            }
            OpenUdp(false, Replay("camera-" + camera + "-ul"));
            break;
        }
        OpenUdp(false, Frames(t.cameraRateMbps * load, t.cameraFps, 0.4));
        break;
    case Activity::Browse:
        m_pageOutstanding = 0;
        m_beacon = OpenTcp(false);
        m_beaconEvent = Simulator::Schedule(Seconds(m_exp->GetValue(t.browseBeaconMeanS, 0)),
                                            &HomeClient::BrowseBeacon,
                                            this,
                                            session);
        RequestBrowsePage(session);
        break;
    }
}

/** Close every session of the current activity. */
void
HomeClient::EndActivity()
{
    ++m_session;
    m_activityEnd.Cancel();
    m_sessionEvent.Cancel();
    m_beaconEvent.Cancel();
    m_beacon = nullptr; // also in m_tcp, stopped below
    for (auto& [id, conn] : m_browse)
    {
        conn.idleClose.Cancel();
        conn.tcp->Stop();
        m_closed.push_back(conn.tcp);
    }
    m_browse.clear();
    for (auto& tcp : m_tcp)
    {
        tcp->Stop();
        m_closed.push_back(tcp);
    }
    for (auto& udp : m_udp)
    {
        udp->Stop();
        m_closed.push_back(udp);
    }
    for (auto& receiver : m_receivers)
    {
        receiver->Stop();
        m_closed.push_back(receiver);
    }
    m_tcp.clear();
    m_udp.clear();
    m_receivers.clear();
    m_state.activity = Activity::Idle;
}

/** Request one lognormal web page; the next follows an exponential think time after it loads. */
void
HomeClient::RequestPage(uint32_t session)
{
    if (session != m_session)
    {
        return;
    }
    const TrafficConfig& t = m_cfg.traffic;
    const double kb =
        std::min(t.webPageMaxKb, t.webPageMedianKb * std::exp(t.webPageSigma * m_normal->GetValue()));
    const auto bytes = static_cast<uint64_t>(kb * 1024.0 * m_cfg.loadScale);
    m_tcp.front()->Push(std::max<uint64_t>(bytes, 1), [this, session]() {
        const double think = m_exp->GetValue(m_cfg.traffic.webThinkMeanS, 0);
        m_sessionEvent = Simulator::Schedule(Seconds(think), &HomeClient::RequestPage, this, session);
    });
}

void
HomeClient::RequestSegment(uint32_t session)
{
    if (session != m_session)
    {
        return;
    }
    auto bytes = static_cast<uint64_t>(m_videoSegmentBytes);
    if (m_recordedVideo)
    {
        const auto& ladder = VideoLibrary(m_cfg.traffic.traceDir)[m_videoTitle];
        const std::size_t rung = ChooseRung();
        if (rung != m_videoRung)
        {
            m_videoRung = rung;
            Log("video-rung", std::to_string(ladder[rung].height) + "p-" +
                                  std::to_string(static_cast<int>(ladder[rung].bps / 1e3)) + "kbps");
        }
        const auto& sizes = ladder[rung].bytes;
        bytes = static_cast<uint64_t>(sizes[m_videoSegment++ % sizes.size()] * m_cfg.loadScale);
    }
    m_segmentStart = Simulator::Now();
    m_segmentBytes = std::max<uint64_t>(bytes, 1);
    m_tcp.front()->Push(m_segmentBytes, [this, session]() { SegmentDone(session); });
}

/**
 * Buffer-based playback: a finished segment adds segmentS of video, playback drains it in
 * real time, and the next request waits until the buffer falls to the target. This gives the
 * usual start-up burst followed by periodic ON/OFF downloads.
 */
void
HomeClient::SegmentDone(uint32_t session)
{
    if (session != m_session)
    {
        return;
    }
    const Time now = Simulator::Now();
    if (m_recordedVideo)
    {
        const double seconds = std::max(1e-6, (now - m_segmentStart).GetSeconds());
        m_throughputBps.push_back(m_segmentBytes * 8.0 / seconds);
        if (m_throughputBps.size() > 3)
        {
            m_throughputBps.pop_front();
        }
    }
    if (m_videoPlaying)
    {
        m_videoBufferS = std::max(0.0, m_videoBufferS - (now - m_videoClock).GetSeconds());
    }
    m_videoBufferS += m_cfg.traffic.videoSegmentS;
    m_videoPlaying = true;
    m_videoClock = now;
    const double wait = std::max(0.0, m_videoBufferS - m_cfg.traffic.videoBufferS);
    m_sessionEvent = Simulator::Schedule(Seconds(wait), &HomeClient::RequestSegment, this, session);
}

/**
 * One page of multi-connection browsing. Same-site navigations (reuseProb) may reuse the
 * connections still open from earlier pages; other connections stay open until their idle
 * timeout, as a browser keeps sockets to sites it has left. The HTML loads first, then the
 * sub-resources: the rest of the page weight split over a lognormal number of connections with
 * exponential shares (a few large objects, many small ones), each starting after a uniform delay
 * up to staggerS. The next page follows an exponential think time after the last fetch.
 */
void
HomeClient::RequestBrowsePage(uint32_t session)
{
    if (session != m_session)
    {
        return;
    }
    const TrafficConfig& t = m_cfg.traffic;
    const double kb =
        std::min(t.webPageMaxKb, t.webPageMedianKb * std::exp(t.webPageSigma * m_normal->GetValue()));
    const auto total = std::max<uint64_t>(2, static_cast<uint64_t>(kb * 1024.0 * m_cfg.loadScale));
    const uint64_t html = std::clamp<uint64_t>(static_cast<uint64_t>(total * t.browseHtmlShare), 1, total - 1);
    const double draw = t.browseConnMedian * std::exp(t.browseConnSigma * m_normal->GetValue());
    const auto conns = static_cast<uint32_t>(std::clamp(std::lround(draw), 1L, static_cast<long>(t.browseConnMax)));
    const bool sameSite = m_uniform->GetValue() < t.browseReuseProb;

    std::vector<double> share(conns);
    for (double& w : share)
    {
        w = m_exp->GetValue(1.0, 0);
    }
    const double sum = std::accumulate(share.begin(), share.end(), 0.0);
    std::vector<uint64_t> bytes(conns);
    std::vector<double> delay(conns, 0.0);
    for (uint32_t i = 0; i < conns; ++i)
    {
        bytes[i] = std::max<uint64_t>(1, static_cast<uint64_t>((total - html) * share[i] / sum));
        delay[i] = i == 0 ? 0.0 : m_uniform->GetValue(0.0, t.browseStaggerS);
    }
    auto pageDone = [this, session]() {
        if (session != m_session || --m_pageOutstanding > 0)
        {
            return;
        }
        const double think = m_exp->GetValue(m_cfg.traffic.webThinkMeanS, 0);
        m_sessionEvent = Simulator::Schedule(Seconds(think), &HomeClient::RequestBrowsePage, this, session);
    };
    m_pageOutstanding = 1;
    BrowseFetch(session, html, sameSite, [this, session, sameSite, bytes, delay, pageDone]() {
        m_pageOutstanding += bytes.size();
        for (std::size_t i = 0; i < bytes.size(); ++i)
        {
            Simulator::Schedule(Seconds(delay[i]), [this, session, sameSite, n = bytes[i], pageDone]() {
                if (session == m_session)
                {
                    BrowseFetch(session, n, sameSite, pageDone);
                }
            });
        }
        pageDone(); // the HTML itself
    });
}

void
HomeClient::BrowseFetch(uint32_t session, uint64_t bytes, bool reuse, std::function<void()> then)
{
    uint32_t id = 0;
    bool found = false;
    if (reuse)
    {
        for (auto& [key, conn] : m_browse)
        {
            if (!conn.busy)
            {
                conn.idleClose.Cancel();
                id = key;
                found = true;
                break;
            }
        }
    }
    if (!found)
    {
        id = ++m_browseIds;
        m_browse[id].tcp = NewTcp(true);
    }
    BrowseConn& conn = m_browse[id];
    conn.busy = true;
    conn.tcp->Push(bytes, [this, session, id, then]() {
        if (session != m_session)
        {
            return;
        }
        if (const auto it = m_browse.find(id); it != m_browse.end())
        {
            it->second.busy = false;
            it->second.idleClose = Simulator::Schedule(Seconds(m_cfg.traffic.browseIdleS),
                                                       &HomeClient::CloseBrowseConn,
                                                       this,
                                                       id);
        }
        then();
    });
}

void
HomeClient::CloseBrowseConn(uint32_t id)
{
    const auto it = m_browse.find(id);
    if (it == m_browse.end() || it->second.busy)
    {
        return;
    }
    it->second.tcp->Stop();
    m_closed.push_back(it->second.tcp);
    m_browse.erase(it);
}

/** A small uplink analytics beacon on the session's long-lived connection. */
void
HomeClient::BrowseBeacon(uint32_t session)
{
    if (session != m_session || !m_beacon)
    {
        return;
    }
    const TrafficConfig& t = m_cfg.traffic;
    m_beacon->Push(std::max<uint64_t>(1, static_cast<uint64_t>(t.browseBeaconBytes * m_cfg.loadScale)), []() {});
    m_beaconEvent = Simulator::Schedule(Seconds(m_exp->GetValue(t.browseBeaconMeanS, 0)),
                                        &HomeClient::BrowseBeacon,
                                        this,
                                        session);
}

/** A TCP sender: server-to-client for downlink, client-to-server for uplink. */
Ptr<TcpObjectSource>
HomeClient::NewTcp(bool downlink)
{
    auto tcp = CreateObject<TcpObjectSource>();
    const auto peer = downlink ? m_ep.staAddr : m_ep.serverAddr;
    tcp->Start(downlink ? m_ep.server : m_ep.sta,
               InetSocketAddress(peer, kTcpSinkPort),
               downlink ? &m_state.offeredDl : &m_state.offeredUl,
               &m_state.tcpRetransmissions);
    return tcp;
}

/** Open a TCP sender for the current activity; EndActivity closes it. */
Ptr<TcpObjectSource>
HomeClient::OpenTcp(bool downlink)
{
    auto tcp = NewTcp(downlink);
    m_tcp.push_back(tcp);
    return tcp;
}

Ptr<UdpFrameSource>
HomeClient::OpenUdp(bool downlink, const UdpFrameSource::Shape& shape)
{
    auto udp = CreateObject<UdpFrameSource>();
    const auto peer = downlink ? m_ep.staAddr : m_ep.serverAddr;
    udp->Start(downlink ? m_ep.server : m_ep.sta,
               InetSocketAddress(peer, kUdpSinkPort),
               shape,
               downlink ? &m_state.offeredDl : &m_state.offeredUl,
               NextUdpStream());
    m_udp.push_back(udp);
    return udp;
}

void
HomeClient::OpenCall(bool downlink, const UdpFrameSource::Shape& shape)
{
    const TrafficConfig& t = m_cfg.traffic;
    if (!t.callAdaptive)
    {
        OpenUdp(downlink, shape);
        return;
    }
    auto receiver = CreateObject<FlowReceiver>();
    const uint16_t port = receiver->Start(downlink ? m_ep.sta : m_ep.server);
    auto udp = CreateObject<UdpFrameSource>();
    udp->Start(downlink ? m_ep.server : m_ep.sta,
               InetSocketAddress(downlink ? m_ep.staAddr : m_ep.serverAddr, port),
               shape,
               downlink ? &m_state.offeredDl : &m_state.offeredUl,
               NextUdpStream());
    udp->EnableAdaptation(receiver, t.callReportS, t.callMinScale);
    m_udp.push_back(udp);
    m_receivers.push_back(receiver);
}

/** Client streams are 10000 + 10c (three used); UDP sources use a disjoint block above
 * 10^8: stream * 10000 + 3k for the k-th source, room for 3333 sources per client. */
int64_t
HomeClient::NextUdpStream()
{
    return m_stream * 10000 + 3 * static_cast<int64_t>(m_udpSources++);
}

/** Fixed-rate video frames with lognormal size variation. */
UdpFrameSource::Shape
HomeClient::Frames(double rateMbps, double fps, double sigma) const
{
    UdpFrameSource::Shape shape;
    shape.intervalS = 1.0 / fps;
    shape.frameBytes = rateMbps * 1e6 / 8.0 / fps;
    shape.sigma = sigma;
    return shape;
}

/**
 * Highest rung the device shows whose declared bitrate is at most abrSafety times the harmonic
 * mean of the last three segment throughputs (dash.js-style rate rule); the lowest rung if none.
 */
std::size_t
HomeClient::ChooseRung() const
{
    const auto& ladder = VideoLibrary(m_cfg.traffic.traceDir)[m_videoTitle];
    double estimate = m_cfg.traffic.videoStartMbps * 1e6;
    if (!m_throughputBps.empty())
    {
        double inverse = 0.0;
        for (const double x : m_throughputBps)
        {
            inverse += 1.0 / x;
        }
        estimate = m_throughputBps.size() / inverse;
    }
    const uint32_t maxHeight = m_cfg.devices[static_cast<std::size_t>(m_type)].maxVideoHeight;
    std::size_t best = 0;
    for (std::size_t r = 0; r < ladder.size(); ++r)
    {
        if (ladder[r].height <= maxHeight && ladder[r].bps <= m_cfg.traffic.videoAbrSafety * estimate)
        {
            best = r;
        }
    }
    return best;
}

UdpFrameSource::Shape
HomeClient::Replay(const std::string& name) const
{
    UdpFrameSource::Shape shape;
    shape.trace = LoadTrace(m_cfg.traffic.traceDir + "/" + name + ".csv");
    shape.traceRate = m_cfg.loadScale;
    return shape;
}

std::string
HomeClient::Pick(const std::string& list)
{
    std::vector<std::string> names;
    std::stringstream in(list);
    for (std::string name; std::getline(in, name, ',');)
    {
        if (!name.empty())
        {
            names.push_back(name);
        }
    }
    NS_ABORT_MSG_IF(names.empty(), "empty trace list");
    return names[std::min<std::size_t>(names.size() - 1,
                                       static_cast<std::size_t>(m_uniform->GetValue() * names.size()))];
}

void
HomeClient::Log(const char* event, const std::string& value)
{
    *m_events << Simulator::Now().GetSeconds() << ',' << m_index << ',' << event << ',' << value
              << '\n';
}

} // namespace ns3
