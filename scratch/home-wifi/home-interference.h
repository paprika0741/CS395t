/*
 * Interference that the home AP does not control: co-channel neighbor BSSs whose
 * downlink load switches on and off, and an optional non-Wi-Fi waveform source.
 */

#ifndef HOME_WIFI_HOME_INTERFERENCE_H
#define HOME_WIFI_HOME_INTERFERENCE_H

#include "home-config.h"
#include "home-traffic.h"

#include "ns3/event-id.h"
#include "ns3/ipv4-address.h"
#include "ns3/object.h"
#include "ns3/random-variable-stream.h"
#include "ns3/waveform-generator.h"

#include <ostream>
#include <vector>

namespace ns3
{

class Node;
class SpectrumChannel;

/** Exponential ON/OFF switch with a trace of transitions; subclasses act on each change. */
class OnOffProcess : public Object
{
  public:
    static TypeId GetTypeId();

    /** Start at a random phase of the stationary ON/OFF process. */
    void StartProcess(double meanOnS, double meanOffS, std::ostream* events, const std::string& name, int64_t stream);
    bool IsOn() const;

  protected:
    virtual void SwitchOn() = 0;
    virtual void SwitchOff() = 0;
    /** Three fresh RNG streams for a traffic source started by this process. */
    int64_t NextSourceStream();

  private:
    void Toggle();

    double m_meanOnS{1.0};
    double m_meanOffS{1.0};
    bool m_on{false};
    std::ostream* m_events{nullptr};
    std::string m_name;
    Ptr<ExponentialRandomVariable> m_exp;
    EventId m_event;
    int64_t m_stream{0};
    uint64_t m_sources{0};
};

/** Downlink UDP load from one neighbor AP to its stations while ON. */
class NeighborLoad : public OnOffProcess
{
  public:
    static TypeId GetTypeId();

    void Setup(double rateMbps, Ptr<Node> ap, const std::vector<Ipv4Address>& stations);

  private:
    void SwitchOn() override;
    void SwitchOff() override;

    double m_rateMbps{0.0};
    Ptr<Node> m_ap;
    std::vector<Ipv4Address> m_stations;
    std::vector<Ptr<UdpFrameSource>> m_sources;
    std::vector<Ptr<UdpFrameSource>> m_closed;
    uint64_t m_offered{0};
};

/** Microwave-like periodic emitter spanning the Wi-Fi channel while ON. */
class WaveformInterferer : public OnOffProcess
{
  public:
    static TypeId GetTypeId();

    void Install(const HomeConfig& cfg,
                 Ptr<Node> node,
                 Ptr<SpectrumChannel> channel,
                 double centerHz,
                 double widthHz);

  private:
    void SwitchOn() override;
    void SwitchOff() override;

    Ptr<WaveformGenerator> m_generator;
};

} // namespace ns3

#endif /* HOME_WIFI_HOME_INTERFERENCE_H */
