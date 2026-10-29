/*
 * Session traffic sources. A client activity opens one or more of these and
 * closes them when the activity ends; sinks are plain PacketSinks.
 */

#ifndef HOME_WIFI_HOME_TRAFFIC_H
#define HOME_WIFI_HOME_TRAFFIC_H

#include "ns3/address.h"
#include "ns3/event-id.h"
#include "ns3/nstime.h"
#include "ns3/object.h"
#include "ns3/random-variable-stream.h"
#include "ns3/socket.h"

#include <cstdint>
#include <deque>
#include <functional>

namespace ns3
{

class Node;
class Packet;
class TcpHeader;
class TcpSocketBase;

/** Every client and the server run a TCP and a UDP PacketSink on these ports. */
constexpr uint16_t kTcpSinkPort = 5000;
constexpr uint16_t kUdpSinkPort = 6000;

/**
 * One TCP connection that either drains queued objects (web pages, video segments) or
 * stays backlogged (bulk transfer). Requested bytes are added to *offered.
 */
class TcpObjectSource : public Object
{
  public:
    static TypeId GetTypeId();

    /** Connect from node to peer. retransmissions counts this connection's TCP retransmissions. */
    void Start(Ptr<Node> node, const Address& peer, uint64_t* offered, uint64_t* retransmissions);
    /** Queue one object; done runs once every byte of it has been acknowledged. */
    void Push(uint64_t bytes, std::function<void()> done);
    /** Keep the send buffer full until Stop. */
    void SetBulk();
    /** Close the connection; pending completions never run. */
    void Stop();

    bool IsConnected() const;
    /** Latest smoothed RTT; zero before the first sample. */
    Time GetSrtt() const;
    uint32_t GetCwnd() const;

  private:
    void Connected(Ptr<Socket> socket);
    void ConnectFailed(Ptr<Socket> socket);
    void SendSpace(Ptr<Socket> socket, uint32_t available);
    /** Write queued (or bulk) bytes into the send buffer, then fire completed objects. */
    void Fill();
    void RttChanged(Time oldValue, Time newValue);
    void CwndChanged(uint32_t oldValue, uint32_t newValue);
    void Retransmitted(Ptr<const Packet> packet,
                       const TcpHeader& header,
                       const Address& local,
                       const Address& peer,
                       Ptr<const TcpSocketBase> socket);

    struct PendingObject
    {
        uint64_t endMark;            ///< Cumulative requested bytes up to this object's end.
        std::function<void()> done;  ///< Completion callback.
    };

    Ptr<Socket> m_socket;
    uint64_t* m_offered{nullptr};
    uint64_t* m_retransmissions{nullptr};
    bool m_connected{false};
    bool m_stopped{false};
    bool m_bulk{false};
    uint64_t m_requested{0}; ///< Cumulative bytes requested by Push.
    uint64_t m_written{0};   ///< Cumulative bytes accepted by the socket.
    uint64_t m_sndBufSize{0}; ///< Send buffer capacity, read once connected.
    std::deque<PendingObject> m_pending;
    Time m_srtt;
    uint32_t m_cwnd{0};
};

/**
 * UDP frames at a fixed or Poisson interval. Each frame has a lognormal size around the mean
 * and is split into packets of at most mtu bytes, sent back to back.
 */
class UdpFrameSource : public Object
{
  public:
    struct Shape
    {
        double intervalS{0.1};
        bool poisson{false};
        double frameBytes{1200.0};
        /** Lognormal sigma of the frame size; 0 keeps every frame at frameBytes. */
        double sigma{0.0};
        uint32_t mtu{1200};
    };

    static TypeId GetTypeId();

    /** Begin sending after a random phase within one interval. Sent bytes are added to *offered. */
    void Start(Ptr<Node> node, const Address& peer, const Shape& shape, uint64_t* offered);
    void Stop();

  private:
    void SendFrame();

    Ptr<Socket> m_socket;
    Shape m_shape;
    uint64_t* m_offered{nullptr};
    Ptr<ExponentialRandomVariable> m_gap;
    Ptr<NormalRandomVariable> m_size;
    Ptr<UniformRandomVariable> m_phase;
    EventId m_event;
};

} // namespace ns3

#endif /* HOME_WIFI_HOME_TRAFFIC_H */
