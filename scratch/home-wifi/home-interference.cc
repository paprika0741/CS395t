#include "home-interference.h"

#include "ns3/double.h"
#include "ns3/inet-socket-address.h"
#include "ns3/non-communicating-net-device.h"
#include "ns3/simulator.h"
#include "ns3/spectrum-channel.h"
#include "ns3/spectrum-model.h"
#include "ns3/spectrum-value.h"
#include "ns3/waveform-generator-helper.h"
#include "ns3/waveform-generator.h"

#include <cmath>

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(OnOffProcess);
NS_OBJECT_ENSURE_REGISTERED(NeighborLoad);
NS_OBJECT_ENSURE_REGISTERED(WaveformInterferer);

TypeId
OnOffProcess::GetTypeId()
{
    static TypeId tid = TypeId("ns3::OnOffProcess").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

/** Process streams are 30000 + 10b; their sources use stream * 10000 + 3k (disjoint from
 * the client blocks above 10^8 because 30000 * 10000 > 10120 * 10000 + 10^4). */
int64_t
OnOffProcess::NextSourceStream()
{
    return m_stream * 10000 + 3 * static_cast<int64_t>(m_sources++);
}

/** Draw the initial state from the stationary ON probability; exponential holding times are
 * memoryless, so the first residual time has the same distribution.
 */
void
OnOffProcess::StartProcess(double meanOnS,
                           double meanOffS,
                           std::ostream* events,
                           const std::string& name,
                           int64_t stream)
{
    m_meanOnS = meanOnS;
    m_meanOffS = meanOffS;
    m_events = events;
    m_name = name;
    m_stream = stream;
    m_exp = CreateObject<ExponentialRandomVariable>();
    m_exp->SetStream(stream);
    auto uniform = CreateObject<UniformRandomVariable>();
    uniform->SetStream(stream + 1);
    m_on = !(uniform->GetValue() < meanOnS / (meanOnS + meanOffS));
    Toggle();
}

bool
OnOffProcess::IsOn() const
{
    return m_on;
}

void
OnOffProcess::Toggle()
{
    m_on = !m_on;
    if (m_on)
    {
        SwitchOn();
    }
    else
    {
        SwitchOff();
    }
    *m_events << Simulator::Now().GetSeconds() << ",," << m_name << ',' << (m_on ? "on" : "off")
              << '\n';
    const double hold = m_exp->GetValue(m_on ? m_meanOnS : m_meanOffS, 0);
    m_event = Simulator::Schedule(Seconds(hold), &OnOffProcess::Toggle, this);
}

TypeId
NeighborLoad::GetTypeId()
{
    static TypeId tid = TypeId("ns3::NeighborLoad").SetParent<OnOffProcess>().SetGroupName("HomeWifi");
    return tid;
}

void
NeighborLoad::Setup(double rateMbps, Ptr<Node> ap, const std::vector<Ipv4Address>& stations)
{
    m_rateMbps = rateMbps;
    m_ap = ap;
    m_stations = stations;
}

/** Split the configured rate evenly over the neighbor's stations, with Poisson packet times. */
void
NeighborLoad::SwitchOn()
{
    if (m_rateMbps <= 0.0)
    {
        return;
    }
    UdpFrameSource::Shape shape;
    shape.frameBytes = 1200;
    shape.poisson = true;
    shape.intervalS = shape.frameBytes * 8.0 / (m_rateMbps * 1e6 / m_stations.size());
    for (const auto& station : m_stations)
    {
        auto source = CreateObject<UdpFrameSource>();
        source->Start(m_ap, InetSocketAddress(station, kUdpSinkPort), shape, &m_offered,
                      NextSourceStream());
        m_sources.push_back(source);
    }
}

void
NeighborLoad::SwitchOff()
{
    for (auto& source : m_sources)
    {
        source->Stop();
        m_closed.push_back(source);
    }
    m_sources.clear();
}

TypeId
WaveformInterferer::GetTypeId()
{
    static TypeId tid =
        TypeId("ns3::WaveformInterferer").SetParent<OnOffProcess>().SetGroupName("HomeWifi");
    return tid;
}

/** Install a waveform generator whose power is spread flat over the Wi-Fi channel. */
void
WaveformInterferer::Install(const HomeConfig& cfg,
                            Ptr<Node> node,
                            Ptr<SpectrumChannel> channel,
                            double centerHz,
                            double widthHz)
{
    BandInfo band;
    band.fl = centerHz - widthHz / 2;
    band.fc = centerHz;
    band.fh = centerHz + widthHz / 2;
    auto psd = Create<SpectrumValue>(Create<SpectrumModel>(Bands{band}));
    *psd = std::pow(10.0, (cfg.waveformPowerDbm - 30.0) / 10.0) / widthHz;

    WaveformGeneratorHelper helper;
    helper.SetChannel(channel);
    helper.SetTxPowerSpectralDensity(psd);
    helper.SetPhyAttribute("Period", TimeValue(Seconds(cfg.waveformPeriodMs / 1e3)));
    helper.SetPhyAttribute("DutyCycle", DoubleValue(cfg.waveformDutyCycle));
    NetDeviceContainer devices = helper.Install(node);
    m_generator = DynamicCast<NonCommunicatingNetDevice>(devices.Get(0))
                      ->GetPhy()
                      ->GetObject<WaveformGenerator>();
}

void
WaveformInterferer::SwitchOn()
{
    m_generator->Start();
}

void
WaveformInterferer::SwitchOff()
{
    m_generator->Stop();
}

} // namespace ns3
