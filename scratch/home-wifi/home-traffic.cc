#include "home-traffic.h"

#include "ns3/abort.h"
#include "ns3/double.h"
#include "ns3/inet-socket-address.h"
#include "ns3/node.h"
#include "ns3/packet.h"
#include "ns3/seq-ts-header.h"
#include "ns3/simulator.h"
#include "ns3/socket.h"
#include "ns3/tcp-header.h"
#include "ns3/tcp-socket-base.h"
#include "ns3/tcp-socket-factory.h"
#include "ns3/udp-socket-factory.h"
#include "ns3/uinteger.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>

namespace ns3
{

Trace
LoadTrace(const std::string& path)
{
    static std::map<std::string, Trace> cache;
    if (const auto it = cache.find(path); it != cache.end())
    {
        return it->second;
    }
    std::ifstream in(path);
    NS_ABORT_MSG_IF(!in, "cannot open trace " << path);
    std::string line;
    std::getline(in, line);
    NS_ABORT_MSG_IF(line.rfind("gap_s,payload_bytes", 0) != 0, path << ": expected header gap_s,payload_bytes");
    auto packets = std::make_shared<std::vector<TracePacket>>();
    while (std::getline(in, line))
    {
        std::istringstream row(line);
        TracePacket p{};
        char comma = 0;
        NS_ABORT_MSG_IF(!(row >> p.gapS >> comma >> p.bytes) || comma != ',' || p.gapS < 0 || p.bytes == 0,
                        path << ": bad row '" << line << "'");
        packets->push_back(p);
    }
    NS_ABORT_MSG_IF(packets->empty(), path << ": empty trace");
    cache[path] = packets;
    return packets;
}

NS_OBJECT_ENSURE_REGISTERED(TcpObjectSource);
NS_OBJECT_ENSURE_REGISTERED(UdpFrameSource);
NS_OBJECT_ENSURE_REGISTERED(FlowReceiver);

namespace
{
/** Largest packet handed to a socket in one call; TCP segments it anyway. */
constexpr uint32_t kWriteChunk = 64 * 1024;
} // namespace

TypeId
TcpObjectSource::GetTypeId()
{
    static TypeId tid = TypeId("ns3::TcpObjectSource").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

/** Create the socket, attach RTT/cwnd/retransmission traces and start the handshake. */
void
TcpObjectSource::Start(Ptr<Node> node,
                       const Address& peer,
                       uint64_t* offered,
                       uint64_t* retransmissions)
{
    m_offered = offered;
    m_retransmissions = retransmissions;
    m_socket = Socket::CreateSocket(node, TcpSocketFactory::GetTypeId());
    m_socket->Bind();
    m_socket->TraceConnectWithoutContext("RTT", MakeCallback(&TcpObjectSource::RttChanged, this));
    m_socket->TraceConnectWithoutContext("CongestionWindow",
                                         MakeCallback(&TcpObjectSource::CwndChanged, this));
    m_socket->TraceConnectWithoutContext("Retransmission",
                                         MakeCallback(&TcpObjectSource::Retransmitted, this));
    m_socket->SetConnectCallback(MakeCallback(&TcpObjectSource::Connected, this),
                                 MakeCallback(&TcpObjectSource::ConnectFailed, this));
    m_socket->SetSendCallback(MakeCallback(&TcpObjectSource::SendSpace, this));
    m_socket->Connect(peer);
}

void
TcpObjectSource::Push(uint64_t bytes, std::function<void()> done)
{
    m_requested += bytes;
    *m_offered += bytes;
    m_pending.push_back({m_requested, std::move(done)});
    Fill();
}

void
TcpObjectSource::SetBulk()
{
    m_bulk = true;
    Fill();
}

void
TcpObjectSource::Stop()
{
    if (m_stopped)
    {
        return;
    }
    m_stopped = true;
    m_replayEvent.Cancel();
    m_pending.clear();
    m_socket->Close();
}

void
TcpObjectSource::ReplayTrace(const Trace& trace, double rate, int64_t stream)
{
    m_trace = trace;
    m_traceRate = rate;
    auto phase = CreateObject<UniformRandomVariable>();
    if (stream >= 0)
    {
        phase->SetStream(stream);
    }
    m_traceNext = static_cast<std::size_t>(phase->GetValue(0.0, 1.0) * trace->size()) % trace->size();
    const double gap = (*trace)[m_traceNext].gapS / rate;
    m_replayEvent = Simulator::Schedule(Seconds(phase->GetValue(0.0, gap)), &TcpObjectSource::ReplayNext, this);
}

/** Queue the next recorded packet's bytes, then wait for the recorded gap to the one after. */
void
TcpObjectSource::ReplayNext()
{
    if (m_stopped)
    {
        return;
    }
    const std::vector<TracePacket>& trace = *m_trace;
    Push(trace[m_traceNext].bytes, []() {});
    m_traceNext = (m_traceNext + 1) % trace.size();
    m_replayEvent = Simulator::Schedule(Seconds(trace[m_traceNext].gapS / m_traceRate),
                                        &TcpObjectSource::ReplayNext,
                                        this);
}

bool
TcpObjectSource::IsConnected() const
{
    return m_connected && !m_stopped;
}

Time
TcpObjectSource::GetSrtt() const
{
    return m_srtt;
}

uint32_t
TcpObjectSource::GetCwnd() const
{
    return m_cwnd;
}

void
TcpObjectSource::Connected(Ptr<Socket> socket)
{
    UintegerValue sndBuf;
    m_socket->GetAttribute("SndBufSize", sndBuf);
    m_sndBufSize = sndBuf.Get();
    m_connected = true;
    Fill();
}

void
TcpObjectSource::ConnectFailed(Ptr<Socket> socket)
{
    m_connected = false;
}

void
TcpObjectSource::SendSpace(Ptr<Socket> socket, uint32_t available)
{
    Fill();
}

void
TcpObjectSource::Fill()
{
    if (!IsConnected())
    {
        return;
    }
    while (true)
    {
        const uint64_t space = m_socket->GetTxAvailable();
        const uint64_t want = m_bulk ? space : std::min(space, m_requested - m_written);
        if (want == 0)
        {
            break;
        }
        const int sent = m_socket->Send(Create<Packet>(std::min<uint64_t>(want, kWriteChunk)));
        if (sent <= 0)
        {
            break;
        }
        m_written += sent;
        if (m_bulk)
        {
            *m_offered += sent;
        }
    }
    // The send buffer holds unsent plus unacknowledged bytes; the rest has been acknowledged.
    const uint64_t acked = m_written - (m_sndBufSize - m_socket->GetTxAvailable());
    while (!m_pending.empty() && m_pending.front().endMark <= acked)
    {
        auto done = std::move(m_pending.front().done);
        m_pending.pop_front();
        done(); // may Push the next object or Stop this source
        if (m_stopped)
        {
            return;
        }
    }
}

void
TcpObjectSource::RttChanged(Time oldValue, Time newValue)
{
    m_srtt = newValue;
}

void
TcpObjectSource::CwndChanged(uint32_t oldValue, uint32_t newValue)
{
    m_cwnd = newValue;
}

void
TcpObjectSource::Retransmitted(Ptr<const Packet> packet,
                               const TcpHeader& header,
                               const Address& local,
                               const Address& peer,
                               Ptr<const TcpSocketBase> socket)
{
    ++*m_retransmissions;
}

TypeId
FlowReceiver::GetTypeId()
{
    static TypeId tid = TypeId("ns3::FlowReceiver").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

uint16_t
FlowReceiver::Start(Ptr<Node> node)
{
    m_socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
    m_socket->Bind();
    m_socket->SetRecvCallback(MakeCallback(&FlowReceiver::Receive, this));
    Address local;
    m_socket->GetSockName(local);
    return InetSocketAddress::ConvertFrom(local).GetPort();
}

void
FlowReceiver::Stop()
{
    if (m_socket)
    {
        m_socket->SetRecvCallback(MakeNullCallback<void, Ptr<Socket>>());
        m_socket->Close();
        m_socket = nullptr;
    }
}

void
FlowReceiver::Receive(Ptr<Socket> socket)
{
    while (Ptr<Packet> packet = socket->Recv())
    {
        SeqTsHeader header;
        if (packet->GetSize() < header.GetSerializedSize())
        {
            continue;
        }
        packet->RemoveHeader(header);
        const double delay = (Simulator::Now() - header.GetTs()).GetSeconds();
        if (!m_any || header.GetSeq() > m_highest)
        {
            m_highest = header.GetSeq();
        }
        if (!m_any || delay < m_minDelay)
        {
            m_minDelay = delay;
        }
        m_any = true;
        ++m_received;
        m_delaySum += delay;
    }
}

FlowReceiver::Report
FlowReceiver::TakeReport()
{
    Report report;
    if (m_any)
    {
        // Packets expected: the sequence numbers covered since the previous report.
        report.expected = m_reportedAny ? m_highest - m_reported : m_highest + 1;
        report.received = m_received;
        report.meanDelayS = m_received ? m_delaySum / m_received : 0.0;
        report.minDelayS = m_minDelay;
        m_reported = m_highest;
        m_reportedAny = true;
    }
    m_received = 0;
    m_delaySum = 0.0;
    return report;
}

TypeId
UdpFrameSource::GetTypeId()
{
    static TypeId tid = TypeId("ns3::UdpFrameSource").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

/** Connect a UDP socket and schedule the first frame at a uniform phase. */
void
UdpFrameSource::Start(Ptr<Node> node,
                      const Address& peer,
                      const Shape& shape,
                      uint64_t* offered,
                      int64_t stream)
{
    m_shape = shape;
    m_offered = offered;
    m_socket = Socket::CreateSocket(node, UdpSocketFactory::GetTypeId());
    m_socket->Bind();
    m_socket->Connect(peer);
    m_gap = CreateObject<ExponentialRandomVariable>();
    m_gap->SetAttribute("Mean", DoubleValue(shape.intervalS));
    m_size = CreateObject<NormalRandomVariable>();
    m_phase = CreateObject<UniformRandomVariable>();
    if (stream >= 0)
    {
        m_gap->SetStream(stream);
        m_size->SetStream(stream + 1);
        m_phase->SetStream(stream + 2);
    }
    if (shape.trace)
    {
        // Start at a random packet of the recording, after a random part of its gap.
        m_next = static_cast<std::size_t>(m_phase->GetValue(0.0, 1.0) * shape.trace->size()) %
                 shape.trace->size();
        const double gap = (*shape.trace)[m_next].gapS / shape.traceRate;
        m_event = Simulator::Schedule(Seconds(m_phase->GetValue(0.0, gap)),
                                      &UdpFrameSource::SendTracePacket,
                                      this);
        return;
    }
    m_event = Simulator::Schedule(Seconds(m_phase->GetValue(0.0, shape.intervalS)),
                                  &UdpFrameSource::SendFrame,
                                  this);
}

void
UdpFrameSource::EnableAdaptation(Ptr<FlowReceiver> receiver, double reportS, double minScale)
{
    m_receiver = receiver;
    m_reportS = reportS;
    m_minScale = minScale;
    m_reportEvent = Simulator::Schedule(Seconds(reportS), &UdpFrameSource::Report, this);
}

double
UdpFrameSource::GetScale() const
{
    return m_scale;
}

/** Take the receiver's counters now; they reach the sender one one-way delay later. */
void
UdpFrameSource::Report()
{
    const FlowReceiver::Report report = m_receiver->TakeReport();
    const double back = report.received ? report.meanDelayS : 0.05;
    Simulator::Schedule(Seconds(back), &UdpFrameSource::ApplyReport, this, report);
    m_reportEvent = Simulator::Schedule(Seconds(m_reportS), &UdpFrameSource::Report, this);
}

void
UdpFrameSource::ApplyReport(FlowReceiver::Report report)
{
    if (!m_socket || report.expected == 0)
    {
        return; // stopped, or nothing reached the receiver yet
    }
    const double lost = report.expected > report.received ? report.expected - report.received : 0.0;
    const double loss = lost / report.expected;
    const double queuing = report.received ? report.meanDelayS - report.minDelayS : 0.0;
    if (loss > 0.10)
    {
        m_scale *= 1.0 - 0.5 * loss;
    }
    else if (queuing > 0.100)
    {
        m_scale *= 0.85;
    }
    else if (loss < 0.02 && queuing < 0.030)
    {
        m_scale *= 1.08;
    }
    m_scale = std::clamp(m_scale, m_minScale, 1.0);
}

/** One packet of bytes; an adaptive flow scales it and prepends sequence number and send time. */
void
UdpFrameSource::SendPayload(uint32_t bytes)
{
    if (!m_receiver)
    {
        *m_offered += bytes;
        m_socket->Send(Create<Packet>(bytes));
        return;
    }
    SeqTsHeader header;
    header.SetSeq(m_seq++);
    const uint32_t size = std::max<uint32_t>(header.GetSerializedSize(),
                                             static_cast<uint32_t>(std::lround(bytes * m_scale)));
    Ptr<Packet> packet = Create<Packet>(size - header.GetSerializedSize());
    packet->AddHeader(header); // stamps the send time
    *m_offered += size;
    m_socket->Send(packet);
}

void
UdpFrameSource::Stop()
{
    m_event.Cancel();
    m_reportEvent.Cancel();
    if (m_socket)
    {
        m_socket->Close();
        m_socket = nullptr;
    }
}

/** Send one frame as MTU-sized packets and schedule the next frame. */
void
UdpFrameSource::SendFrame()
{
    const double s = m_shape.sigma;
    // exp(sigma*N - sigma^2/2) has mean 1, so the configured mean rate is kept.
    const double scale = s > 0.0 ? std::exp(s * m_size->GetValue() - 0.5 * s * s) : 1.0;
    uint64_t remaining = std::max<uint64_t>(1, std::llround(m_shape.frameBytes * scale));
    while (remaining > 0)
    {
        const uint32_t size = std::min<uint64_t>(remaining, m_shape.mtu);
        SendPayload(size);
        remaining -= size;
    }
    const double gap =
        m_shape.poisson ? m_gap->GetValue()
                        : m_shape.intervalS * (1.0 + m_shape.jitter * m_phase->GetValue(-1.0, 1.0));
    m_event = Simulator::Schedule(Seconds(gap), &UdpFrameSource::SendFrame, this);
}

/** Send the next packet of the recorded flow, then wait for the recorded gap to the one after. */
void
UdpFrameSource::SendTracePacket()
{
    const std::vector<TracePacket>& trace = *m_shape.trace;
    SendPayload(trace[m_next].bytes);
    m_next = (m_next + 1) % trace.size();
    m_event = Simulator::Schedule(Seconds(trace[m_next].gapS / m_shape.traceRate),
                                  &UdpFrameSource::SendTracePacket,
                                  this);
}

} // namespace ns3
