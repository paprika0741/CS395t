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
#include <memory>
#include <string>
#include <vector>

namespace ns3
{

class Node;
class Packet;
class TcpHeader;
class TcpSocketBase;

/** One packet of a recorded flow: time since the previous packet and UDP payload bytes. */
struct TracePacket
{
    double gapS;
    uint32_t bytes;
};
using Trace = std::shared_ptr<const std::vector<TracePacket>>;

/** Read a replay trace (CSV with header 'gap_s,payload_bytes'); cached, aborts if unreadable. */
Trace LoadTrace(const std::string& path);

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

    /** Upload a recorded packet sequence through this connection: each packet's bytes are queued
     * at its recorded time (from a random packet, looped; gaps divided by rate). TCP decides when
     * they go out, so the source backs off under congestion. stream pins the start-point draw. */
    void ReplayTrace(const Trace& trace, double rate, int64_t stream);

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
    void ReplayNext();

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
    Trace m_trace;            ///< Replayed upload, if any.
    double m_traceRate{1.0};
    std::size_t m_traceNext{0};
    EventId m_replayEvent;
};

/**
 * Receiving end of an adaptive flow (calls): its own UDP socket on an ephemeral port. Each packet
 * carries a sequence number and send time (SeqTsHeader); the receiver sums what one receiver
 * report would carry: packets expected and received, and one-way delay.
 */
class FlowReceiver : public Object
{
  public:
    struct Report
    {
        uint64_t expected{0};
        uint64_t received{0};
        double meanDelayS{0.0};  ///< over this report's packets; 0 if none
        double minDelayS{0.0};   ///< lowest one-way delay of the flow so far (propagation baseline)
    };

    static TypeId GetTypeId();
    /** Bind on node; returns the port. */
    uint16_t Start(Ptr<Node> node);
    void Stop();
    /** Counters since the previous report. */
    Report TakeReport();

  private:
    void Receive(Ptr<Socket> socket);

    Ptr<Socket> m_socket;
    bool m_any{false};
    uint32_t m_highest{0};      ///< highest sequence number received
    uint32_t m_reported{0};     ///< highest sequence number at the previous report
    bool m_reportedAny{false};
    uint64_t m_received{0};
    double m_delaySum{0.0};
    double m_minDelay{0.0};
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
        /** Fixed-period sources draw each gap uniformly in intervalS * (1 +/- jitter), so
         * frame counts per bin do not alias with the bin length. Ignored when poisson. */
        double jitter{0.1};
        /** Replay this recorded packet sequence instead (from a random packet, looped); the
         * fields above are then unused. Gaps are divided by traceRate (a load scale). */
        Trace trace;
        double traceRate{1.0};
    };

    static TypeId GetTypeId();

    /** Begin sending after a random phase within one interval. Sent bytes are added to *offered.
     * A nonnegative stream pins the source's three random variables to streams
     * stream..stream+2, so matched-seed runs stay matched when other traffic changes. */
    void Start(Ptr<Node> node, const Address& peer, const Shape& shape, uint64_t* offered,
               int64_t stream = -1);
    /**
     * Adapt the encoder rate to receiver reports, a simplified WebRTC (GCC-style) controller:
     * every reportS the receiver's counters reach the sender after one more one-way delay; loss
     * above 10% cuts the rate by half the loss share, queuing delay (mean minus the flow's minimum
     * one-way delay) above 100 ms cuts it by 15%, and a clean report (loss below 2%, queuing
     * delay below 30 ms) raises it by 8%, up to the recorded rate. Packet sizes are scaled; the
     * timing of the recording is kept. Call after Start.
     */
    void EnableAdaptation(Ptr<FlowReceiver> receiver, double reportS, double minScale);
    void Stop();
    /** Current encoder rate as a share of the recorded rate. */
    double GetScale() const;

  private:
    void SendFrame();
    void SendTracePacket();
    /** Send bytes (scaled when adaptive) as one packet carrying a SeqTsHeader when adaptive. */
    void SendPayload(uint32_t bytes);
    void Report();
    void ApplyReport(FlowReceiver::Report report);

    Ptr<Socket> m_socket;
    Shape m_shape;
    uint64_t* m_offered{nullptr};
    Ptr<ExponentialRandomVariable> m_gap;
    Ptr<NormalRandomVariable> m_size;
    Ptr<UniformRandomVariable> m_phase;
    EventId m_event;
    std::size_t m_next{0}; ///< Next packet of the replayed trace.
    Ptr<FlowReceiver> m_receiver; ///< Set when adaptive.
    double m_reportS{1.0};
    double m_minScale{0.1};
    double m_scale{1.0};
    uint32_t m_seq{0};
    EventId m_reportEvent;
};

} // namespace ns3

#endif /* HOME_WIFI_HOME_TRAFFIC_H */
