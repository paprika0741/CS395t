#include "home-config.h"

#include "common/json.h"

#include "ns3/abort.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <numeric>
#include <set>
#include <system_error>

namespace ns3
{

namespace
{

constexpr std::array<const char*, kDeviceCount> kDeviceNames{"phone", "laptop", "tv", "console",
                                                              "camera"};
constexpr std::array<const char*, kActivityCount> kActivityNames{
    "idle", "web", "video", "call", "gaming", "download", "upload", "camera", "browse"};

/** Applies optional JSON values onto a config and remembers every key it understands, so a
 * misspelled key aborts instead of silently keeping a default.
 */
class ConfigReader
{
  public:
    explicit ConfigReader(const std::string& path)
        : m_path(path),
          m_root(LoadJsonFile(path))
    {
    }

    /** Overlay a number when present; the parse function also checks its format. */
    template <typename T, typename Parse>
    void Number(const std::string& key, T& field, Parse parse)
    {
        m_known.insert(key);
        if (const std::optional<std::string> text = JsonGet(m_root, key))
        {
            field = static_cast<T>(parse(*text, key));
        }
    }

    void Double(const std::string& key, double& field)
    {
        Number(key, field, JsonDouble);
    }

    void Uint(const std::string& key, uint32_t& field)
    {
        uint64_t value = field;
        Number(key, value, JsonUint);
        NS_ABORT_MSG_IF(value > 0xffffffffu, key << " too large");
        field = static_cast<uint32_t>(value);
    }

    void Bool(const std::string& key, bool& field)
    {
        Number(key, field, JsonBool);
    }

    void String(const std::string& key, std::string& field)
    {
        m_known.insert(key);
        if (const std::optional<std::string> text = JsonGet(m_root, key))
        {
            field = *text;
        }
    }

    /** Abort on any leaf key that no overlay call consumed. */
    void RejectUnknown() const
    {
        RejectUnknown(m_root, "");
    }

  private:
    void RejectUnknown(const JsonNode& node, const std::string& prefix) const
    {
        for (const auto& [name, child] : node.children)
        {
            const std::string key = prefix.empty() ? name : prefix + "." + name;
            if (child.isMap)
            {
                RejectUnknown(child, key);
            }
            else
            {
                NS_ABORT_MSG_IF(!m_known.contains(key), m_path << ": unknown config key '" << key << "'");
            }
        }
    }

    std::string m_path;           ///< Config file, for diagnostics.
    JsonNode m_root;              ///< Parsed document.
    std::set<std::string> m_known; ///< Every key an overlay call asked for.
};

/** Abort unless the value is strictly positive. */
void
RequirePositive(double value, const char* key)
{
    NS_ABORT_MSG_IF(!(value > 0.0), key << " must be > 0");
}

} // namespace

const char*
DeviceTypeToString(DeviceType type)
{
    return kDeviceNames[static_cast<std::size_t>(type)];
}

const char*
ActivityToString(Activity activity)
{
    return kActivityNames[static_cast<std::size_t>(activity)];
}

/** Default device profiles: relative activity weights, churn and walking behavior. */
HomeConfig::HomeConfig()
{
    //                  idle web video call gaming download upload camera browse
    devices[0].weights = {4.0, 3.0, 2.0, 1.0, 0.5, 0.3, 0.3, 0.0, 2.0}; // phone
    devices[1].weights = {3.0, 3.0, 1.5, 1.5, 0.0, 1.0, 0.7, 0.0, 2.0}; // laptop
    devices[2].weights = {2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // tv
    devices[3].weights = {3.0, 0.0, 0.5, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0}; // console
    devices[4].weights = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}; // camera
    devices[0].churn = devices[1].churn = true;
    devices[0].mobile = devices[1].mobile = true;
    devices[0].maxVideoHeight = 1080; // phone
    devices[1].maxVideoHeight = 1440; // laptop
    devices[4].dualBand = false;      // camera: 2.4 GHz only
}

/** Overlay every documented JSON key onto the defaults and validate the combination. */
HomeConfig
LoadHomeConfig(const std::string& path)
{
    HomeConfig cfg;
    ConfigReader in(path);

    in.Double("time.simTime", cfg.simTime);
    in.Double("time.warmUp", cfg.warmUp);
    in.Uint("time.sampleIntervalMs", cfg.sampleIntervalMs);
    in.Uint("time.channelUpdateMs", cfg.channelUpdateMs);

    in.String("wifi.standard", cfg.standard);
    in.String("wifi.band", cfg.band);
    in.Uint("wifi.channelWidthMhz", cfg.channelWidthMhz);
    in.Uint("wifi.spatialStreams", cfg.spatialStreams);
    in.String("wifi.phyModel", cfg.phyModel);
    in.String("wifi.rateManager", cfg.rateManager);
    in.Double("wifi.apTxPowerDbm", cfg.apTxPowerDbm);
    in.Double("wifi.staTxPowerDbm", cfg.staTxPowerDbm);
    in.String("wifi.ofdma", cfg.ofdma);
    in.Bool("wifi.dualBand", cfg.dualBand);
    in.Double("wifi.steerRssiDbm", cfg.steerRssiDbm);

    in.Double("channel.pathLossExponent", cfg.pathLossExponent);
    in.Double("channel.referenceLossDb", cfg.referenceLossDb);
    in.Double("channel.wallLossDb", cfg.wallLossDb);
    in.Double("channel.wallSpacingM", cfg.wallSpacingM);
    in.Uint("channel.maxWalls", cfg.maxWalls);
    in.Double("channel.shadowingSigmaDb", cfg.shadowingSigmaDb);
    in.Double("channel.shadowingTauS", cfg.shadowingTauS);
    in.Double("channel.blockageRatePerMin", cfg.blockageRatePerMin);
    in.Double("channel.blockageMeanS", cfg.blockageMeanS);
    in.Double("channel.blockageDepthDb", cfg.blockageDepthDb);
    in.Double("channel.nakagamiM", cfg.nakagamiM);

    in.Double("home.widthM", cfg.homeWidthM);
    in.Double("home.depthM", cfg.homeDepthM);
    in.Double("home.minDistanceM", cfg.minDistanceM);

    in.Uint("clients.count", cfg.clientCount);
    in.Double("clients.activityTimeScale", cfg.activityTimeScale);
    in.Double("clients.loadScale", cfg.loadScale);
    for (std::size_t d = 0; d < kDeviceCount; ++d)
    {
        const std::string device = kDeviceNames[d];
        in.Double("clients.deviceMix." + device, cfg.deviceMix[d]);
        in.Bool("devices." + device + ".churn", cfg.devices[d].churn);
        in.Bool("devices." + device + ".mobile", cfg.devices[d].mobile);
        in.Uint("devices." + device + ".maxVideoHeight", cfg.devices[d].maxVideoHeight);
        in.Bool("devices." + device + ".dualBand", cfg.devices[d].dualBand);
        for (std::size_t a = 0; a < kActivityCount; ++a)
        {
            in.Double("devices." + device + "." + kActivityNames[a], cfg.devices[d].weights[a]);
        }
    }
    for (std::size_t a = 0; a < kActivityCount; ++a)
    {
        in.Double(std::string("activities.") + kActivityNames[a] + ".meanDwellS", cfg.meanDwellS[a]);
    }

    TrafficConfig& t = cfg.traffic;
    in.Double("traffic.web.pageMedianKb", t.webPageMedianKb);
    in.Double("traffic.web.pageSigma", t.webPageSigma);
    in.Double("traffic.web.pageMaxKb", t.webPageMaxKb);
    in.Double("traffic.web.thinkMeanS", t.webThinkMeanS);
    in.Double("traffic.browse.connMedian", t.browseConnMedian);
    in.Double("traffic.browse.connSigma", t.browseConnSigma);
    in.Uint("traffic.browse.connMax", t.browseConnMax);
    in.Double("traffic.browse.htmlShare", t.browseHtmlShare);
    in.Double("traffic.browse.staggerS", t.browseStaggerS);
    in.Double("traffic.browse.reuseProb", t.browseReuseProb);
    in.Double("traffic.browse.idleS", t.browseIdleS);
    in.Double("traffic.browse.beaconMeanS", t.browseBeaconMeanS);
    in.Uint("traffic.browse.beaconBytes", t.browseBeaconBytes);
    in.Double("traffic.video.minMbps", t.videoMinMbps);
    in.Double("traffic.video.maxMbps", t.videoMaxMbps);
    in.Double("traffic.video.segmentS", t.videoSegmentS);
    in.Double("traffic.video.bufferS", t.videoBufferS);
    in.Double("traffic.call.rateMbps", t.callRateMbps);
    in.Double("traffic.call.fps", t.callFps);
    in.Double("traffic.gaming.hz", t.gamingHz);
    in.Double("traffic.gaming.ulHz", t.gamingUlHz);
    in.Uint("traffic.gaming.dlBytes", t.gamingDlBytes);
    in.Uint("traffic.gaming.ulBytes", t.gamingUlBytes);
    in.Double("traffic.camera.rateMbps", t.cameraRateMbps);
    in.Double("traffic.camera.fps", t.cameraFps);
    in.Double("traffic.keepalive.meanS", t.keepaliveMeanS);
    in.Uint("traffic.keepalive.bytes", t.keepaliveBytes);
    in.String("traffic.traceDir", t.traceDir);
    in.String("traffic.call.apps", t.callApps);
    in.String("traffic.camera.traces", t.cameraTraces);
    in.Double("traffic.video.abrSafety", t.videoAbrSafety);
    in.Double("traffic.video.startMbps", t.videoStartMbps);
    in.Bool("traffic.call.adaptive", t.callAdaptive);
    in.Double("traffic.call.reportS", t.callReportS);
    in.Double("traffic.call.minScale", t.callMinScale);
    in.Bool("traffic.camera.tcp", t.cameraTcp);

    in.Bool("churn.enabled", cfg.churnEnabled);
    in.Double("churn.meanPresentS", cfg.meanPresentS);
    in.Double("churn.meanAbsentS", cfg.meanAbsentS);
    in.Double("churn.minAbsentS", cfg.minAbsentS);

    in.Bool("mobility.enabled", cfg.mobilityEnabled);
    in.Double("mobility.speedMps", cfg.walkSpeedMps);
    in.Double("mobility.pauseMeanS", cfg.walkPauseMeanS);

    in.Double("wan.rateMbps", cfg.wanRateMbps);
    in.Double("wan.delayMs", cfg.wanDelayMs);

    in.Uint("interference.neighborBss", cfg.neighborBss);
    in.Uint("interference.neighborStas", cfg.neighborStas);
    in.Double("interference.neighborDistanceM", cfg.neighborDistanceM);
    in.Double("interference.neighborWallLossDb", cfg.neighborWallLossDb);
    in.Double("interference.neighborRateMbps", cfg.neighborRateMbps);
    in.Double("interference.neighborApTxPowerDbm", cfg.neighborApTxPowerDbm);
    in.Double("interference.neighborMeanOnS", cfg.neighborMeanOnS);
    in.Double("interference.neighborMeanOffS", cfg.neighborMeanOffS);
    in.Bool("interference.waveform.enabled", cfg.waveformEnabled);
    in.Double("interference.waveform.powerDbm", cfg.waveformPowerDbm);
    in.Double("interference.waveform.distanceM", cfg.waveformDistanceM);
    in.Double("interference.waveform.periodMs", cfg.waveformPeriodMs);
    in.Double("interference.waveform.dutyCycle", cfg.waveformDutyCycle);
    in.Double("interference.waveform.meanOnS", cfg.waveformMeanOnS);
    in.Double("interference.waveform.meanOffS", cfg.waveformMeanOffS);

    in.String("output.prefix", cfg.outputPrefix);
    in.RejectUnknown();

    NS_ABORT_MSG_IF(cfg.simTime <= cfg.warmUp + 1.0, "time.simTime must exceed time.warmUp by > 1 s");
    NS_ABORT_MSG_IF(cfg.warmUp < 1.0, "time.warmUp must be >= 1 s so clients can associate");
    NS_ABORT_MSG_IF(cfg.sampleIntervalMs < 10, "time.sampleIntervalMs must be >= 10");
    NS_ABORT_MSG_IF(cfg.channelUpdateMs < 10, "time.channelUpdateMs must be >= 10");

    NS_ABORT_MSG_IF(cfg.standard != "80211ax" && cfg.standard != "80211ac" && cfg.standard != "80211n",
                    "wifi.standard must be 80211ax, 80211ac or 80211n");
    NS_ABORT_MSG_IF(cfg.band != "5GHz" && cfg.band != "2.4GHz", "wifi.band must be 5GHz or 2.4GHz");
    NS_ABORT_MSG_IF(cfg.standard == "80211ac" && cfg.band != "5GHz", "80211ac requires wifi.band 5GHz");
    NS_ABORT_MSG_IF(cfg.channelWidthMhz != 20 && cfg.channelWidthMhz != 40 &&
                        cfg.channelWidthMhz != 80 && cfg.channelWidthMhz != 160,
                    "wifi.channelWidthMhz must be 20, 40, 80 or 160");
    NS_ABORT_MSG_IF(cfg.band == "2.4GHz" && cfg.channelWidthMhz > 40,
                    "2.4GHz supports 20 or 40 MHz channels");
    NS_ABORT_MSG_IF(cfg.standard == "80211n" && cfg.channelWidthMhz > 40,
                    "80211n supports 20 or 40 MHz channels");
    NS_ABORT_MSG_IF(cfg.spatialStreams < 1 || cfg.spatialStreams > 4,
                    "wifi.spatialStreams must be 1..4");
    NS_ABORT_MSG_IF(cfg.phyModel != "spectrum" && cfg.phyModel != "yans",
                    "wifi.phyModel must be spectrum or yans");
    NS_ABORT_MSG_IF(cfg.waveformEnabled && cfg.phyModel != "spectrum",
                    "interference.waveform requires wifi.phyModel spectrum");
    NS_ABORT_MSG_IF(cfg.ofdma != "off" && cfg.ofdma != "dl" && cfg.ofdma != "dl-ul",
                    "wifi.ofdma must be off, dl or dl-ul");
    NS_ABORT_MSG_IF(cfg.ofdma != "off" && cfg.standard != "80211ax", "wifi.ofdma requires 80211ax");
    // A Yans PHY cannot receive HE MU PPDUs: clients lose the AP as soon as DL OFDMA starts.
    NS_ABORT_MSG_IF(cfg.ofdma != "off" && cfg.phyModel != "spectrum", "wifi.ofdma requires wifi.phyModel spectrum");
    NS_ABORT_MSG_IF(cfg.dualBand && cfg.band != "5GHz", "wifi.dualBand adds a 2.4 GHz radio to a 5GHz AP");
    NS_ABORT_MSG_IF(cfg.dualBand && cfg.phyModel != "spectrum", "wifi.dualBand requires wifi.phyModel spectrum");

    RequirePositive(cfg.pathLossExponent, "channel.pathLossExponent");
    NS_ABORT_MSG_IF(cfg.wallLossDb < 0 || cfg.shadowingSigmaDb < 0 || cfg.blockageDepthDb < 0 ||
                        cfg.blockageRatePerMin < 0 || cfg.nakagamiM < 0,
                    "channel losses, rates and nakagamiM must be >= 0");
    RequirePositive(cfg.wallSpacingM, "channel.wallSpacingM");
    RequirePositive(cfg.shadowingTauS, "channel.shadowingTauS");
    RequirePositive(cfg.blockageMeanS, "channel.blockageMeanS");
    NS_ABORT_MSG_IF(cfg.nakagamiM > 0 && cfg.nakagamiM < 0.5, "channel.nakagamiM must be 0 or >= 0.5");

    RequirePositive(cfg.homeWidthM, "home.widthM");
    RequirePositive(cfg.homeDepthM, "home.depthM");
    NS_ABORT_MSG_IF(cfg.minDistanceM < 0.5 ||
                        2 * cfg.minDistanceM >= std::min(cfg.homeWidthM, cfg.homeDepthM),
                    "home.minDistanceM must be >= 0.5 m and leave room inside the home");

    NS_ABORT_MSG_IF(cfg.clientCount < 1 || cfg.clientCount > 64, "clients.count must be 1..64");
    RequirePositive(cfg.activityTimeScale, "clients.activityTimeScale");
    RequirePositive(cfg.loadScale, "clients.loadScale");
    NS_ABORT_MSG_IF(std::accumulate(cfg.deviceMix.begin(), cfg.deviceMix.end(), 0.0) <= 0.0,
                    "clients.deviceMix must have a positive weight");
    for (std::size_t d = 0; d < kDeviceCount; ++d)
    {
        const auto& weights = cfg.devices[d].weights;
        NS_ABORT_MSG_IF(cfg.deviceMix[d] < 0, "clients.deviceMix weights must be >= 0");
        NS_ABORT_MSG_IF(*std::min_element(weights.begin(), weights.end()) < 0,
                        "devices." << kDeviceNames[d] << " weights must be >= 0");
        NS_ABORT_MSG_IF(cfg.deviceMix[d] > 0 &&
                            std::accumulate(weights.begin(), weights.end(), 0.0) <= 0.0,
                        "devices." << kDeviceNames[d] << " needs a positive activity weight");
    }
    for (std::size_t a = 0; a < kActivityCount; ++a)
    {
        NS_ABORT_MSG_IF(!(cfg.meanDwellS[a] > 0.0),
                        "activities." << kActivityNames[a] << ".meanDwellS must be > 0");
    }

    RequirePositive(t.webPageMedianKb, "traffic.web.pageMedianKb");
    NS_ABORT_MSG_IF(t.webPageSigma < 0, "traffic.web.pageSigma must be >= 0");
    NS_ABORT_MSG_IF(t.webPageMaxKb < t.webPageMedianKb, "traffic.web.pageMaxKb must be >= median");
    RequirePositive(t.webThinkMeanS, "traffic.web.thinkMeanS");
    NS_ABORT_MSG_IF(!(t.browseConnMedian >= 1.0), "traffic.browse.connMedian must be >= 1");
    NS_ABORT_MSG_IF(t.browseConnSigma < 0, "traffic.browse.connSigma must be >= 0");
    NS_ABORT_MSG_IF(t.browseConnMax < 1, "traffic.browse.connMax must be >= 1");
    NS_ABORT_MSG_IF(!(t.browseHtmlShare > 0 && t.browseHtmlShare < 1), "traffic.browse.htmlShare must be in (0, 1)");
    NS_ABORT_MSG_IF(t.browseStaggerS < 0, "traffic.browse.staggerS must be >= 0");
    NS_ABORT_MSG_IF(t.browseReuseProb < 0 || t.browseReuseProb > 1, "traffic.browse.reuseProb must be in [0, 1]");
    RequirePositive(t.browseIdleS, "traffic.browse.idleS");
    RequirePositive(t.browseBeaconMeanS, "traffic.browse.beaconMeanS");
    NS_ABORT_MSG_IF(t.browseBeaconBytes == 0, "traffic.browse.beaconBytes must be > 0");
    RequirePositive(t.videoMinMbps, "traffic.video.minMbps");
    NS_ABORT_MSG_IF(t.videoMaxMbps < t.videoMinMbps, "traffic.video.maxMbps must be >= minMbps");
    RequirePositive(t.videoSegmentS, "traffic.video.segmentS");
    NS_ABORT_MSG_IF(t.videoBufferS < t.videoSegmentS, "traffic.video.bufferS must be >= segmentS");
    RequirePositive(t.callRateMbps, "traffic.call.rateMbps");
    RequirePositive(t.callFps, "traffic.call.fps");
    RequirePositive(t.gamingHz, "traffic.gaming.hz");
    RequirePositive(t.gamingUlHz, "traffic.gaming.ulHz");
    RequirePositive(t.videoAbrSafety, "traffic.video.abrSafety");
    RequirePositive(t.videoStartMbps, "traffic.video.startMbps");
    RequirePositive(t.callReportS, "traffic.call.reportS");
    NS_ABORT_MSG_IF(t.callMinScale <= 0 || t.callMinScale > 1, "traffic.call.minScale must be in (0, 1]");
    NS_ABORT_MSG_IF(t.gamingDlBytes == 0 || t.gamingUlBytes == 0, "traffic.gaming sizes must be > 0");
    RequirePositive(t.cameraRateMbps, "traffic.camera.rateMbps");
    RequirePositive(t.cameraFps, "traffic.camera.fps");
    RequirePositive(t.keepaliveMeanS, "traffic.keepalive.meanS");
    NS_ABORT_MSG_IF(t.keepaliveBytes == 0, "traffic.keepalive.bytes must be > 0");

    RequirePositive(cfg.meanPresentS, "churn.meanPresentS");
    RequirePositive(cfg.meanAbsentS, "churn.meanAbsentS");
    NS_ABORT_MSG_IF(cfg.minAbsentS < 2.0, "churn.minAbsentS must be >= 2 s (beacon-loss timeout)");

    RequirePositive(cfg.walkSpeedMps, "mobility.speedMps");
    NS_ABORT_MSG_IF(cfg.walkPauseMeanS < 0, "mobility.pauseMeanS must be >= 0");

    RequirePositive(cfg.wanRateMbps, "wan.rateMbps");
    NS_ABORT_MSG_IF(cfg.wanDelayMs < 0, "wan.delayMs must be >= 0");

    NS_ABORT_MSG_IF(cfg.neighborBss > 4, "interference.neighborBss must be 0..4");
    if (cfg.neighborBss > 0)
    {
        NS_ABORT_MSG_IF(cfg.neighborStas < 1 || cfg.neighborStas > 8,
                        "interference.neighborStas must be 1..8");
        RequirePositive(cfg.neighborDistanceM, "interference.neighborDistanceM");
        NS_ABORT_MSG_IF(cfg.neighborWallLossDb < 0 || cfg.neighborRateMbps < 0,
                        "interference neighbor loss and rate must be >= 0");
        RequirePositive(cfg.neighborMeanOnS, "interference.neighborMeanOnS");
        RequirePositive(cfg.neighborMeanOffS, "interference.neighborMeanOffS");
    }
    if (cfg.waveformEnabled)
    {
        RequirePositive(cfg.waveformDistanceM, "interference.waveform.distanceM");
        RequirePositive(cfg.waveformPeriodMs, "interference.waveform.periodMs");
        NS_ABORT_MSG_IF(cfg.waveformDutyCycle <= 0 || cfg.waveformDutyCycle > 1,
                        "interference.waveform.dutyCycle must be in (0, 1]");
        RequirePositive(cfg.waveformMeanOnS, "interference.waveform.meanOnS");
        RequirePositive(cfg.waveformMeanOffS, "interference.waveform.meanOffS");
    }
    NS_ABORT_MSG_IF(cfg.outputPrefix.empty(), "output.prefix must be set");
    return cfg;
}

/** Validate the prefix, create the trace directory and return its path. */
std::string
PrepareOutputDirectory(const HomeConfig& cfg, const std::string& outDir)
{
    for (unsigned char c : cfg.outputPrefix)
    {
        const bool ok = std::isalnum(c) || c == '-' || c == '_' || c == '.';
        NS_ABORT_MSG_IF(!ok, "output.prefix may contain only letters, digits, '.', '_' and '-'");
    }
    NS_ABORT_MSG_IF(cfg.outputPrefix == "." || cfg.outputPrefix == "..",
                    "output.prefix is not a file name");

    std::filesystem::path dir = outDir;
    if (outDir.empty())
    {
        // Launched from ns-3-dev, scratch/home-wifi is the symlink back into the repository.
        std::filesystem::path root = std::filesystem::current_path();
        const std::filesystem::path scenario = root / "scratch" / "home-wifi";
        if (std::filesystem::exists(scenario))
        {
            root = std::filesystem::weakly_canonical(scenario).parent_path().parent_path();
        }
        dir = root / "results" / "home-wifi" / cfg.outputPrefix;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    NS_ABORT_MSG_IF(ec, "cannot create trace directory " << dir);
    return dir.string();
}

} // namespace ns3
