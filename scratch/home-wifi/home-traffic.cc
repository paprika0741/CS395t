#include "home-traffic.h"

#include "ns3/double.h"
#include "ns3/node.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include "ns3/socket.h"
#include "ns3/tcp-header.h"
#include "ns3/tcp-socket-base.h"
#include "ns3/tcp-socket-factory.h"
#include "ns3/udp-socket-factory.h"
#include "ns3/uinteger.h"

#include <algorithm>
#include <cmath>

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(TcpObjectSource);
NS_OBJECT_ENSURE_REGISTERED(UdpFrameSource);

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
    m_pending.clear();
    m_socket->Close();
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
UdpFrameSource::GetTypeId()
{
    static TypeId tid = TypeId("ns3::UdpFrameSource").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

/** Connect a UDP socket and schedule the first frame at a uniform phase. */
void
UdpFrameSource::Start(Ptr<Node> node, const Address& peer, const Shape& shape, uint64_t* offered)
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
    m_event = Simulator::Schedule(Seconds(m_phase->GetValue(0.0, shape.intervalS)),
                                  &UdpFrameSource::SendFrame,
                                  this);
}

void
UdpFrameSource::Stop()
{
    m_event.Cancel();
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
    *m_offered += remaining;
    while (remaining > 0)
    {
        const uint32_t size = std::min<uint64_t>(remaining, m_shape.mtu);
        m_socket->Send(Create<Packet>(size));
        remaining -= size;
    }
    const double gap = m_shape.poisson ? m_gap->GetValue() : m_shape.intervalS;
    m_event = Simulator::Schedule(Seconds(gap), &UdpFrameSource::SendFrame, this);
}

} // namespace ns3
