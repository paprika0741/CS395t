/*
 * Shared home Wi-Fi network observed from the access point.
 *
 *   server --WAN-- AP (home router) ~~ Wi-Fi ~~ home clients
 *                   ~~ co-channel neighbor BSSs, optional non-Wi-Fi interferer
 *
 * Clients arrive and leave, follow latent activity processes (web, video, calls,
 * gaming, bulk transfers, camera upload) and see time-varying indoor links. The
 * AP observer writes regularly sampled per-client and AP-wide traces.
 *
 * Setup is one JSON file: config/config.json
 */

#include "ap-observer.h"
#include "home-channel.h"
#include "home-client.h"
#include "home-config.h"
#include "home-interference.h"
#include "home-traffic.h"

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-helper.h"
#include "ns3/interference-helper.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/multi-model-spectrum-channel.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/propagation-module.h"
#include "ns3/spectrum-wifi-helper.h"
#include "ns3/traffic-control-layer.h"
#include "ns3/wifi-module.h"
#include "ns3/yans-wifi-helper.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("HomeWifi");

namespace
{

/** Fixed random-stream blocks, so each component's draws are independent of the others. */
constexpr int64_t kPlacementStream = 50000;
constexpr int64_t kClientStream = 10000;
constexpr int64_t kLinkStream = 20000;
constexpr int64_t kInterferenceStream = 30000;

WifiStandard
ParseStandard(const std::string& standard)
{
    if (standard == "80211ax")
    {
        return WIFI_STANDARD_80211ax;
    }
    return standard == "80211ac" ? WIFI_STANDARD_80211ac : WIFI_STANDARD_80211n;
}

/** Fixed position (z = 1 m) for an infrastructure node. */
void
Place(Ptr<Node> node, double x, double y)
{
    auto mobility = CreateObject<ConstantPositionMobilityModel>();
    mobility->SetPosition(Vector(x, y, 1.0));
    node->AggregateObject(mobility);
}

/**
 * Place a client uniformly in the home rectangle (AP at its center), at least minDistanceM
 * from the AP. Mobile clients walk between random points of the home with exponential pauses.
 */
void
PlaceClient(const HomeConfig& cfg, Ptr<Node> node, bool mobile, Ptr<UniformRandomVariable> u)
{
    Vector position(0, 0, 1.0);
    do
    {
        position.x = u->GetValue(-cfg.homeWidthM / 2, cfg.homeWidthM / 2);
        position.y = u->GetValue(-cfg.homeDepthM / 2, cfg.homeDepthM / 2);
    } while (std::hypot(position.x, position.y) < cfg.minDistanceM);
    if (!mobile)
    {
        Place(node, position.x, position.y);
        return;
    }
    auto area = CreateObject<RandomRectanglePositionAllocator>();
    area->SetX(CreateObjectWithAttributes<UniformRandomVariable>(
        "Min", DoubleValue(-cfg.homeWidthM / 2), "Max", DoubleValue(cfg.homeWidthM / 2)));
    area->SetY(CreateObjectWithAttributes<UniformRandomVariable>(
        "Min", DoubleValue(-cfg.homeDepthM / 2), "Max", DoubleValue(cfg.homeDepthM / 2)));
    area->SetZ(1.0);
    auto walk = CreateObject<RandomWaypointMobilityModel>();
    walk->SetAttribute("PositionAllocator", PointerValue(area));
    walk->SetAttribute("Speed",
                       PointerValue(CreateObjectWithAttributes<UniformRandomVariable>(
                           "Min", DoubleValue(0.5 * cfg.walkSpeedMps),
                           "Max", DoubleValue(1.5 * cfg.walkSpeedMps))));
    walk->SetAttribute("Pause",
                       PointerValue(CreateObjectWithAttributes<ExponentialRandomVariable>(
                           "Mean", DoubleValue(cfg.walkPauseMeanS))));
    walk->SetPosition(position);
    node->AggregateObject(walk);
}

/** Draw a device type from the configured mix. */
DeviceType
DrawDevice(const HomeConfig& cfg, Ptr<UniformRandomVariable> u)
{
    double total = 0.0;
    for (double w : cfg.deviceMix)
    {
        total += w;
    }
    double draw = u->GetValue(0.0, total);
    std::size_t type = 0;
    for (std::size_t d = 0; d < kDeviceCount; ++d)
    {
        if (cfg.deviceMix[d] <= 0.0)
        {
            continue;
        }
        type = d;
        if (draw < cfg.deviceMix[d])
        {
            break;
        }
        draw -= cfg.deviceMix[d];
    }
    return static_cast<DeviceType>(type);
}


/**
 * Memory diagnostics (only with the environment variable HW_MEMDIAG set): every 5 s of
 * simulated time, the process RSS and, per Wi-Fi device, the interference helper's recorded
 * power changes, whether it is marked as receiving, and the MAC queue lengths.
 */
void
MemDiag()
{
    std::ifstream status("/proc/self/status");
    std::string line;
    std::string rss = "?";
    while (std::getline(status, line))
    {
        if (line.rfind("VmRSS:", 0) == 0)
        {
            rss = line.substr(6);
        }
    }
    std::cout << "memdiag t=" << Simulator::Now().GetSeconds() << " rss=" << rss << '\n';
    for (auto it = NodeList::Begin(); it != NodeList::End(); ++it)
    {
        for (uint32_t d = 0; d < (*it)->GetNDevices(); ++d)
        {
            auto dev = DynamicCast<WifiNetDevice>((*it)->GetDevice(d));
            if (!dev)
            {
                continue;
            }
            for (uint8_t l = 0; l < dev->GetNPhys(); ++l)
            {
                auto phy = dev->GetPhy(l);
                auto ih = phy->GetInterferenceHelper();
                std::size_t queued = 0;
                for (auto ac : {AC_BE, AC_BK, AC_VI, AC_VO})
                {
                    if (auto txop = dev->GetMac()->GetQosTxop(ac))
                    {
                        queued += txop->GetWifiMacQueue()->GetNPackets();
                    }
                }
                std::cout << "memdiag   node=" << (*it)->GetId() << " dev=" << d
                          << " state=" << phy->GetState()->GetState()
                          << " nichanges=" << (ih ? ih->GetNiChangeCount() : 0)
                          << " rxing=" << (ih ? ih->IsRxing(phy->GetCurrentFrequencyRange()) : false)
                          << " macq=" << queued << '\n';
                if (ih && ih->IsRxing(phy->GetCurrentFrequencyRange()) && !phy->IsStateRx())
                {
                    std::cout << "memdiag     stuck? " << phy->GetRxDebugState() << '\n';
                }
            }
        }
    }
    Simulator::Schedule(Seconds(5), &MemDiag);
}

} // namespace

/** Build the home, its neighbors and the interferer, run, and write traces and a summary. */
int
main(int argc, char* argv[])
{
    std::string configPath = "scratch/home-wifi/config/config.json";
    std::string outDir;

    CommandLine cmd(__FILE__);
    cmd.AddValue("config", "Run config JSON", configPath);
    cmd.AddValue("outDir", "Trace directory (default results/home-wifi/<output.prefix>)", outDir);
    cmd.Parse(argc, argv);

    const auto wallStart = std::chrono::steady_clock::now();
    const HomeConfig cfg = LoadHomeConfig(configPath);
    const std::string dir = PrepareOutputDirectory(cfg, outDir);
    const Time simStop = Seconds(cfg.simTime);

    // Hosts behave like current Linux: CUBIC, 1448-byte segments, autotuned (large) buffers and
    // a 40 ms delayed-ACK timeout.
    Config::SetDefault("ns3::TcpL4Protocol::SocketType", TypeIdValue(TcpCubic::GetTypeId()));
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1448));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(4 << 20));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(4 << 20));
    // Linux's minimum delayed-ACK timeout (ns-3's default is 200 ms).
    Config::SetDefault("ns3::TcpSocket::DelAckTimeout", TimeValue(MilliSeconds(40)));
    // A packet still undelivered 2 s after it was last seen counts as lost.
    Config::SetDefault("ns3::FlowMonitor::MaxPerHopDelay", TimeValue(Seconds(2)));

    // Home clients, neighbors and the waveform source draw positions from separate streams, so
    // adding a neighbor or the waveform does not change the home's own draws (matched seeds).
    auto placement = CreateObject<UniformRandomVariable>();
    placement->SetStream(kPlacementStream);
    auto neighborPlacement = CreateObject<UniformRandomVariable>();
    neighborPlacement->SetStream(kPlacementStream + 1);
    auto waveformPlacement = CreateObject<UniformRandomVariable>();
    waveformPlacement->SetStream(kPlacementStream + 2);

    // Nodes and positions. The AP is at the center of the home; the server is behind the WAN.
    auto server = CreateObject<Node>();
    auto ap = CreateObject<Node>();
    NodeContainer clients;
    clients.Create(cfg.clientCount);
    Place(server, 0, 0);
    Place(ap, 0, 0);
    std::vector<DeviceType> devices;
    std::vector<bool> mobile;
    for (uint32_t c = 0; c < cfg.clientCount; ++c)
    {
        devices.push_back(DrawDevice(cfg, placement));
        mobile.push_back(cfg.mobilityEnabled &&
                         cfg.devices[static_cast<std::size_t>(devices.back())].mobile);
        PlaceClient(cfg, clients.Get(c), mobile.back(), placement);
    }
    // Band steering at association: a dual-band AP sends single-band devices, and dual-band
    // clients whose expected 5 GHz signal (log-distance plus walls at the initial position) is
    // below steerRssiDbm, to its 2.4 GHz radio. Clients keep their band for the run.
    std::vector<bool> band24(cfg.clientCount, false);
    for (uint32_t c = 0; cfg.dualBand && c < cfg.clientCount; ++c)
    {
        const Vector p = clients.Get(c)->GetObject<MobilityModel>()->GetPosition();
        const double d = std::max(1.0, std::hypot(p.x, p.y));
        const double walls = std::min<double>(cfg.maxWalls, std::floor(d / cfg.wallSpacingM));
        const double rssi = cfg.apTxPowerDbm - cfg.referenceLossDb -
                            10.0 * cfg.pathLossExponent * std::log10(d) - walls * cfg.wallLossDb;
        band24[c] = !cfg.devices[static_cast<std::size_t>(devices[c])].dualBand || rssi < cfg.steerRssiDbm;
    }

    // Indoor channel: log-distance, then per-node walls/shadowing/blockage and the apartment
    // boundary, then per-frame Nakagami fading.
    auto pathLoss = CreateObject<LogDistancePropagationLossModel>();
    pathLoss->SetAttribute("Exponent", DoubleValue(cfg.pathLossExponent));
    pathLoss->SetAttribute("ReferenceDistance", DoubleValue(1.0));
    pathLoss->SetAttribute("ReferenceLoss", DoubleValue(cfg.referenceLossDb));
    auto homeLoss = CreateObject<HomeLossModel>();
    homeLoss->SetBoundaryLoss(cfg.neighborWallLossDb);
    pathLoss->SetNext(homeLoss);
    if (cfg.nakagamiM > 0)
    {
        auto fading = CreateObject<NakagamiPropagationLossModel>();
        for (const char* m : {"m0", "m1", "m2"})
        {
            fading->SetAttribute(m, DoubleValue(cfg.nakagamiM));
        }
        homeLoss->SetNext(fading);
    }
    auto delay = CreateObject<ConstantSpeedPropagationDelayModel>();

    // Neighbor apartments: an AP at neighborDistanceM in a random direction, stations nearby.
    std::vector<NodeContainer> neighbors(cfg.neighborBss);
    for (uint32_t b = 0; b < cfg.neighborBss; ++b)
    {
        neighbors[b].Create(1 + cfg.neighborStas);
        const double angle = neighborPlacement->GetValue(0.0, 2 * std::numbers::pi);
        const double x = cfg.neighborDistanceM * std::cos(angle);
        const double y = cfg.neighborDistanceM * std::sin(angle);
        Place(neighbors[b].Get(0), x, y);
        for (uint32_t s = 1; s <= cfg.neighborStas; ++s)
        {
            Place(neighbors[b].Get(s), x + neighborPlacement->GetValue(-4, 4),
                  y + neighborPlacement->GetValue(-4, 4));
        }
        for (uint32_t i = 0; i < neighbors[b].GetN(); ++i)
        {
            homeLoss->SetZone(neighbors[b].Get(i)->GetObject<MobilityModel>(), b + 1);
        }
    }

    // Wi-Fi: every BSS shares one channel, PHY model and rate manager.
    WifiHelper wifi;
    wifi.SetStandard(ParseStandard(cfg.standard));
    wifi.SetRemoteStationManager(cfg.rateManager);
    SpectrumWifiPhyHelper spectrumPhy;
    YansWifiPhyHelper yansPhy;
    Ptr<MultiModelSpectrumChannel> spectrumChannel;
    const bool spectrum = cfg.phyModel == "spectrum";
    if (spectrum)
    {
        spectrumChannel = CreateObject<MultiModelSpectrumChannel>();
        spectrumChannel->AddPropagationLossModel(pathLoss);
        spectrumChannel->SetPropagationDelayModel(delay);
        spectrumPhy.SetChannel(spectrumChannel);
    }
    else
    {
        auto channel = CreateObject<YansWifiChannel>();
        channel->SetPropagationLossModel(pathLoss);
        channel->SetPropagationDelayModel(delay);
        yansPhy.SetChannel(channel);
    }
    WifiPhyHelper& phy = spectrum ? static_cast<WifiPhyHelper&>(spectrumPhy) : yansPhy;
    const std::string band = cfg.band == "5GHz" ? "BAND_5GHZ" : "BAND_2_4GHZ";
    const std::string mainChannel = "{0, " + std::to_string(cfg.channelWidthMhz) + ", " + band + ", 0}";
    const std::string channel24 = "{0, 20, BAND_2_4GHZ, 0}";
    phy.Set("ChannelSettings", StringValue(mainChannel));
    phy.Set("Antennas", UintegerValue(cfg.spatialStreams));
    phy.Set("MaxSupportedTxSpatialStreams", UintegerValue(cfg.spatialStreams));
    phy.Set("MaxSupportedRxSpatialStreams", UintegerValue(cfg.spatialStreams));

    // Install one BSS (AP first, then its stations) with the given SSID and AP power.
    // wifi.apTxPowerDbm sets the home AP only, so sweeping it leaves the neighbors unchanged.
    // The home AP runs the OFDMA scheduler when wifi.ofdma is on; neighbor APs never do.
    auto installBss = [&](const std::string& ssid, Ptr<Node> apNode, NodeContainer stations,
                          double apPowerDbm, const std::string& channelSettings, bool ofdma) {
        phy.Set("ChannelSettings", StringValue(channelSettings));
        WifiMacHelper apMac;
        phy.Set("TxPowerStart", DoubleValue(apPowerDbm));
        phy.Set("TxPowerEnd", DoubleValue(apPowerDbm));
        apMac.SetType("ns3::ApWifiMac", "Ssid", SsidValue(Ssid(ssid)));
        if (ofdma)
        {
            apMac.SetMultiUserScheduler("ns3::RrMultiUserScheduler",
                                        "EnableUlOfdma", BooleanValue(cfg.ofdma == "dl-ul"),
                                        "EnableBsrp", BooleanValue(false));
        }
        NetDeviceContainer result = wifi.Install(phy, apMac, apNode);
        WifiMacHelper staMac;
        phy.Set("TxPowerStart", DoubleValue(cfg.staTxPowerDbm));
        phy.Set("TxPowerEnd", DoubleValue(cfg.staTxPowerDbm));
        staMac.SetType("ns3::StaWifiMac", "Ssid", SsidValue(Ssid(ssid)));
        result.Add(wifi.Install(phy, staMac, stations));
        phy.Set("ChannelSettings", StringValue(mainChannel));
        return result;
    };
    // Home: the main radio with its clients, then (dual-band) the 2.4 GHz radio with the
    // steered clients. Each radio is its own BSS with the same SSID and its own subnet.
    NodeContainer clientsMain;
    NodeContainer clients24;
    for (uint32_t c = 0; c < cfg.clientCount; ++c)
    {
        (band24[c] ? clients24 : clientsMain).Add(clients.Get(c));
    }
    const bool ofdma = cfg.ofdma != "off";
    NetDeviceContainer homeDevices = installBss("home", ap, clientsMain, cfg.apTxPowerDbm, mainChannel, ofdma);
    NetDeviceContainer homeDevices24;
    if (cfg.dualBand)
    {
        homeDevices24 = installBss("home", ap, clients24, cfg.apTxPowerDbm, channel24, ofdma);
    }
    // Device of each client, in client order.
    std::vector<Ptr<WifiNetDevice>> clientDevice(cfg.clientCount);
    {
        uint32_t mainIndex = 1;
        uint32_t index24 = 1;
        for (uint32_t c = 0; c < cfg.clientCount; ++c)
        {
            clientDevice[c] = DynamicCast<WifiNetDevice>(
                band24[c] ? homeDevices24.Get(index24++) : homeDevices.Get(mainIndex++));
        }
    }
    std::vector<NetDeviceContainer> neighborDevices;
    for (uint32_t b = 0; b < cfg.neighborBss; ++b)
    {
        NodeContainer stations;
        for (uint32_t s = 1; s < neighbors[b].GetN(); ++s)
        {
            stations.Add(neighbors[b].Get(s));
        }
        neighborDevices.push_back(installBss("neighbor-" + std::to_string(b), neighbors[b].Get(0), stations,
                                             cfg.neighborApTxPowerDbm, mainChannel, false));
    }
    // Home streams first: the neighbors' devices come last, so their number does not shift the
    // fading and mobility streams of the home.
    int64_t stream = 100;
    stream += WifiHelper::AssignStreams(homeDevices, stream);
    if (cfg.dualBand)
    {
        stream += WifiHelper::AssignStreams(homeDevices24, stream);
    }
    stream += pathLoss->AssignStreams(stream);
    for (uint32_t c = 0; c < cfg.clientCount; ++c)
    {
        stream += clients.Get(c)->GetObject<MobilityModel>()->AssignStreams(stream);
    }
    for (auto& devicesOfBss : neighborDevices)
    {
        stream += WifiHelper::AssignStreams(devicesOfBss, stream);
    }

    // IP: WAN /30, home LAN behind the AP, one subnet per neighbor BSS.
    InternetStackHelper internet;
    internet.Install(server);
    internet.Install(ap);
    internet.Install(clients);
    for (auto& nodes : neighbors)
    {
        internet.Install(nodes);
    }
    PointToPointHelper wan;
    wan.SetDeviceAttribute("DataRate", DataRateValue(DataRate(cfg.wanRateMbps * 1e6)));
    wan.SetChannelAttribute("Delay", TimeValue(Seconds(cfg.wanDelayMs / 1e3)));
    NetDeviceContainer wanDevices = wan.Install(server, ap);
    Ipv4AddressHelper address;
    address.SetBase("10.0.0.0", "255.255.255.252");
    Ipv4InterfaceContainer wanIfs = address.Assign(wanDevices);
    const Ipv4Address serverAddr = wanIfs.GetAddress(0);
    address.SetBase("192.168.1.0", "255.255.255.0");
    Ipv4InterfaceContainer homeIfs = address.Assign(homeDevices);
    Ipv4InterfaceContainer homeIfs24;
    if (cfg.dualBand)
    {
        address.SetBase("192.168.2.0", "255.255.255.0");
        homeIfs24 = address.Assign(homeDevices24);
    }
    // Address of each client and of the AP radio that serves it.
    std::vector<Ipv4Address> clientAddr(cfg.clientCount);
    std::vector<Ipv4Address> gatewayAddr(cfg.clientCount);
    {
        uint32_t mainIndex = 1;
        uint32_t index24 = 1;
        for (uint32_t c = 0; c < cfg.clientCount; ++c)
        {
            clientAddr[c] = band24[c] ? homeIfs24.GetAddress(index24++) : homeIfs.GetAddress(mainIndex++);
            gatewayAddr[c] = band24[c] ? homeIfs24.GetAddress(0) : homeIfs.GetAddress(0);
        }
    }
    std::vector<std::vector<Ipv4Address>> neighborStations(cfg.neighborBss);
    for (uint32_t b = 0; b < cfg.neighborBss; ++b)
    {
        address.SetBase(("192.168." + std::to_string(11 + b) + ".0").c_str(), "255.255.255.0");
        Ipv4InterfaceContainer ifs = address.Assign(neighborDevices[b]);
        for (uint32_t s = 1; s < ifs.GetN(); ++s)
        {
            neighborStations[b].push_back(ifs.GetAddress(s));
        }
    }
    // Static routes: global routing would treat the shared radio channel as one link with
    // several subnets. Neighbor traffic stays on-link.
    Ipv4StaticRoutingHelper routing;
    routing.GetStaticRouting(server->GetObject<Ipv4>())
        ->AddNetworkRouteTo("192.168.1.0", "255.255.255.0", wanIfs.GetAddress(1), 1);
    if (cfg.dualBand)
    {
        routing.GetStaticRouting(server->GetObject<Ipv4>())
            ->AddNetworkRouteTo("192.168.2.0", "255.255.255.0", wanIfs.GetAddress(1), 1);
    }
    for (uint32_t c = 0; c < cfg.clientCount; ++c)
    {
        routing.GetStaticRouting(clients.Get(c)->GetObject<Ipv4>())->SetDefaultRoute(gatewayAddr[c], 1);
    }

    // Every host absorbs TCP and UDP on fixed ports.
    PacketSinkHelper tcpSink("ns3::TcpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), kTcpSinkPort));
    PacketSinkHelper udpSink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), kUdpSinkPort));
    ApplicationContainer sinks;
    sinks.Add(tcpSink.Install(server));
    sinks.Add(udpSink.Install(server));
    sinks.Add(tcpSink.Install(clients));
    sinks.Add(udpSink.Install(clients));
    for (auto& nodes : neighbors)
    {
        sinks.Add(udpSink.Install(nodes));
    }
    sinks.Start(Seconds(0));
    sinks.Stop(simStop);

    FlowMonitorHelper flowHelper;
    NodeContainer monitored(server, ap);
    monitored.Add(clients);
    Ptr<FlowMonitor> monitor = flowHelper.Install(monitored);

    std::ofstream events(dir + "/events.csv");
    NS_ABORT_MSG_IF(!events, "cannot open " << dir << "/events.csv");
    events << "time_s,client,event,value\n";
    std::ofstream clientInfo(dir + "/clients.csv");
    NS_ABORT_MSG_IF(!clientInfo, "cannot open " << dir << "/clients.csv");
    clientInfo << "client,device,churn,mobile,present_at_start,mac,ip,x_m,y_m,distance_m,band\n";

    // Clients, each with its own link dynamics and activity process.
    auto apDevice = DynamicCast<WifiNetDevice>(homeDevices.Get(0));
    auto apDevice24 = cfg.dualBand ? DynamicCast<WifiNetDevice>(homeDevices24.Get(0)) : nullptr;
    auto apMobility = ap->GetObject<MobilityModel>();
    ApObserver::Inputs observed;
    observed.apDevice = apDevice;
    observed.apDevice24 = apDevice24;
    observed.apNode = ap;
    for (uint32_t c = 0; c < cfg.clientCount; ++c)
    {
        auto device = clientDevice[c];
        auto mobility = clients.Get(c)->GetObject<MobilityModel>();
        auto link = CreateObject<ClientLinkDynamics>();
        link->Setup(cfg, homeLoss, mobility, apMobility, kLinkStream + 10 * c);
        link->SetBand24(band24[c]);
        link->Start();

        HomeClient::Endpoints endpoints;
        endpoints.sta = clients.Get(c);
        endpoints.server = server;
        endpoints.device = device;
        endpoints.staAddr = clientAddr[c];
        endpoints.serverAddr = serverAddr;
        endpoints.apAddr = (band24[c] ? apDevice24 : apDevice)->GetMac()->GetAddress();
        auto client = CreateObject<HomeClient>();
        client->Setup(cfg, c, devices[c], endpoints, &events, kClientStream + 10 * c);
        const double presentShare = cfg.meanPresentS / (cfg.meanPresentS + cfg.meanAbsentS);
        const bool present = !client->Churns() || placement->GetValue() < presentShare;
        client->Start(present);

        const Vector p = mobility->GetPosition();
        clientInfo << c << ',' << DeviceTypeToString(devices[c]) << ',' << client->Churns() << ','
                   << mobile[c] << ',' << present << ',' << device->GetMac()->GetAddress() << ','
                   << endpoints.staAddr << ',' << p.x << ',' << p.y << ',' << link->GetDistanceM()
                   << ',' << (band24[c] ? "2.4GHz" : cfg.band) << '\n';
        observed.clientDevices.push_back(device);
        observed.clientBand24.push_back(band24[c]);
        observed.clientAddrs.push_back(endpoints.staAddr);
        observed.clients.push_back(client);
        observed.links.push_back(link);
    }
    clientInfo.close();

    // Interference starts after the neighbor stations have associated.
    for (uint32_t b = 0; b < cfg.neighborBss; ++b)
    {
        auto load = CreateObject<NeighborLoad>();
        load->Setup(cfg.neighborRateMbps, neighbors[b].Get(0), neighborStations[b]);
        const int64_t loadStream = kInterferenceStream + 10 * b;
        Simulator::Schedule(Seconds(1), [load, &cfg, &events, b, loadStream]() {
            load->StartProcess(cfg.neighborMeanOnS, cfg.neighborMeanOffS, &events,
                               "neighbor-" + std::to_string(b), loadStream);
        });
        observed.neighbors.push_back(load);
    }
    if (cfg.waveformEnabled)
    {
        auto node = CreateObject<Node>();
        const double angle = waveformPlacement->GetValue(0.0, 2 * std::numbers::pi);
        Place(node, cfg.waveformDistanceM * std::cos(angle), cfg.waveformDistanceM * std::sin(angle));
        auto waveform = CreateObject<WaveformInterferer>();
        const auto apPhy = apDevice->GetPhy();
        waveform->Install(cfg, node, spectrumChannel, apPhy->GetFrequency() * 1e6,
                          apPhy->GetChannelWidth() * 1e6);
        Simulator::Schedule(Seconds(1), [waveform, &cfg, &events]() {
            waveform->StartProcess(cfg.waveformMeanOnS, cfg.waveformMeanOffS, &events, "waveform",
                                   kInterferenceStream + 1000);
        });
        observed.waveform = waveform;
    }

    observed.monitor = monitor;
    observed.classifier = DynamicCast<Ipv4FlowClassifier>(flowHelper.GetClassifier());
    observed.apQueueDisc = ap->GetObject<TrafficControlLayer>()->GetRootQueueDiscOnDevice(apDevice);
    if (apDevice24)
    {
        observed.apQueueDisc24 = ap->GetObject<TrafficControlLayer>()->GetRootQueueDiscOnDevice(apDevice24);
    }
    auto observer = CreateObject<ApObserver>();
    observer->Setup(cfg, observed, dir);
    observer->Start(Seconds(cfg.warmUp));

    const auto apPhy = apDevice->GetPhy();
    std::cout << "config file=" << configPath << " traces=" << dir << '\n';
    std::cout << "config simTime=" << cfg.simTime << "s warmUp=" << cfg.warmUp
              << "s sampleIntervalMs=" << cfg.sampleIntervalMs << '\n';
    std::cout << "config wifi " << cfg.standard << ' ' << cfg.band << " channel="
              << +apPhy->GetChannelNumber() << " (" << apPhy->GetFrequency() << " MHz, "
              << cfg.channelWidthMhz << " MHz) nss=" << cfg.spatialStreams << " phy=" << cfg.phyModel
              << " rate=" << cfg.rateManager << '\n';
    std::cout << "config ofdma=" << cfg.ofdma << " dualBand=" << cfg.dualBand
              << " clients24=" << std::count(band24.begin(), band24.end(), true) << '\n';
    std::cout << "config clients=" << cfg.clientCount << " churn=" << cfg.churnEnabled
              << " mobility=" << cfg.mobilityEnabled << " loadScale=" << cfg.loadScale
              << " activityTimeScale=" << cfg.activityTimeScale << '\n';
    std::cout << "config interference neighborBss=" << cfg.neighborBss
              << " neighborRateMbps=" << cfg.neighborRateMbps << " waveform=" << cfg.waveformEnabled
              << '\n';
    std::cout << "config wan=" << cfg.wanRateMbps << " Mbps/" << cfg.wanDelayMs
              << " ms apQueueDisc=" << (observed.apQueueDisc ? observed.apQueueDisc->GetInstanceTypeId().GetName() : "none")
              << '\n';

    if (std::getenv("HW_MEMDIAG"))
    {
        Simulator::Schedule(Seconds(1), &MemDiag);
    }
    Simulator::Stop(simStop);
    Simulator::Run();
    const uint64_t bins = observer->Finish();
    events.close();

    const double wallS =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wallStart).count();
    std::ofstream summary(dir + "/summary.json");
    NS_ABORT_MSG_IF(!summary, "cannot open " << dir << "/summary.json");
    summary << "{\n  \"config\": \"" << configPath << "\",\n  \"rngRun\": "
            << RngSeedManager::GetRun() << ",\n  \"bins\": " << bins
            << ",\n  \"sampleIntervalMs\": " << cfg.sampleIntervalMs
            << ",\n  \"clients\": " << cfg.clientCount << ",\n  \"wallSeconds\": " << wallS
            << "\n}\n";
    std::cout << "result bins=" << bins << " wallSeconds=" << wallS << '\n';

    Simulator::Destroy();
    return 0;
}
