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
#include <limits>
#include <numeric>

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
    for (const auto& tcp : m_tcp)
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
                      downlink ? &m_state.offeredDl : &m_state.offeredUl);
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
        OpenUdp(true, Frames(t.callRateMbps * load, t.callFps, 0.3));
        OpenUdp(false, Frames(t.callRateMbps * load, t.callFps, 0.3));
        break;
    case Activity::Gaming: {
        UdpFrameSource::Shape tick;
        tick.intervalS = 1.0 / t.gamingHz;
        tick.sigma = 0.2;
        tick.frameBytes = t.gamingDlBytes;
        OpenUdp(true, tick);
        tick.frameBytes = t.gamingUlBytes;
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
        OpenUdp(false, Frames(t.cameraRateMbps * load, t.cameraFps, 0.4));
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
    m_tcp.clear();
    m_udp.clear();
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
    const auto bytes = static_cast<uint64_t>(m_videoSegmentBytes);
    m_tcp.front()->Push(std::max<uint64_t>(bytes, 1), [this, session]() { SegmentDone(session); });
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

/** Open a TCP sender: server-to-client for downlink, client-to-server for uplink. */
Ptr<TcpObjectSource>
HomeClient::OpenTcp(bool downlink)
{
    auto tcp = CreateObject<TcpObjectSource>();
    const auto peer = downlink ? m_ep.staAddr : m_ep.serverAddr;
    tcp->Start(downlink ? m_ep.server : m_ep.sta,
               InetSocketAddress(peer, kTcpSinkPort),
               downlink ? &m_state.offeredDl : &m_state.offeredUl,
               &m_state.tcpRetransmissions);
    m_tcp.push_back(tcp);
    return tcp;
}

void
HomeClient::OpenUdp(bool downlink, const UdpFrameSource::Shape& shape)
{
    auto udp = CreateObject<UdpFrameSource>();
    const auto peer = downlink ? m_ep.staAddr : m_ep.serverAddr;
    udp->Start(downlink ? m_ep.server : m_ep.sta,
               InetSocketAddress(peer, kUdpSinkPort),
               shape,
               downlink ? &m_state.offeredDl : &m_state.offeredUl);
    m_udp.push_back(udp);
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

void
HomeClient::Log(const char* event, const std::string& value)
{
    *m_events << Simulator::Now().GetSeconds() << ',' << m_index << ',' << event << ',' << value
              << '\n';
}

} // namespace ns3
