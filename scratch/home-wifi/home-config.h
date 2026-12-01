/*
 * One home Wi-Fi run config. Loaded from config/config.json.
 */

#ifndef HOME_WIFI_HOME_CONFIG_H
#define HOME_WIFI_HOME_CONFIG_H

#include <array>
#include <cstdint>
#include <string>

namespace ns3
{

/** Client hardware class; decides which activities a client can perform and whether it leaves. */
enum class DeviceType : uint8_t
{
    Phone,
    Laptop,
    Tv,
    Console,
    Camera,
};
constexpr std::size_t kDeviceCount = 5;

/** Latent user activity. The integer value is written to the trace as a label. */
enum class Activity : uint8_t
{
    Idle,
    Web,
    Video,
    Call,
    Gaming,
    Download,
    Upload,
    Camera,
    /** Multi-connection web browsing (appended so the older activity labels keep their values). */
    Browse,
};
constexpr std::size_t kActivityCount = 9;

const char* DeviceTypeToString(DeviceType type);
const char* ActivityToString(Activity activity);

/** Activity selection weights and lifecycle flags of one device type. */
struct DeviceProfile
{
    std::array<double, kActivityCount> weights{};
    /** Leaves and rejoins the home network (phones, laptops). */
    bool churn{false};
    /** Walks around the home when mobility is enabled. */
    bool mobile{false};
    /** Tallest video rendition the screen asks for (recorded ladder only). */
    uint32_t maxVideoHeight{2160};
    /** Has a 5 GHz radio; single-band devices (most cameras) always join the 2.4 GHz radio. */
    bool dualBand{true};
};

/** Per-activity traffic shapes. Rates and sizes are scaled by HomeConfig::loadScale. */
struct TrafficConfig
{
    // Page weight: lognormal fitted to the HTTP Archive Web Almanac 2025 page-weight
    // percentiles (mobile/desktop medians 2,164/2,412 KB, 10th 516/607 KB, 90th 8,337/9,179 KB).
    double webPageMedianKb{2285.0};
    double webPageSigma{1.07};
    double webPageMaxKb{30000.0};
    double webThinkMeanS{6.0};
    // Multi-connection browsing ("browse"): the same page weight and think time as web, but each
    // page is fetched as a browser does. Its HTML comes first on one connection; once it has
    // loaded, the sub-resources are spread over several parallel connections that open at
    // staggered times (resource discovery while parsing) to the page's origins. The number of
    // connections per page is lognormal (HTTP Archive Web Almanac: about a dozen connections
    // per median page, a long tail past 40). Connections stay open while idle for idleS and a
    // same-site navigation (reuseProb) reuses them; a separate uplink connection carries
    // analytics beacons for the whole session.
    double browseConnMedian{10.0};
    double browseConnSigma{0.6};
    uint32_t browseConnMax{40};
    double browseHtmlShare{0.03};
    double browseStaggerS{1.0};
    double browseReuseProb{0.5};
    double browseIdleS{30.0};
    double browseBeaconMeanS{15.0};
    uint32_t browseBeaconBytes{2000};
    double videoMinMbps{2.0};
    double videoMaxMbps{12.0};
    double videoSegmentS{4.0};
    double videoBufferS{20.0};
    double callRateMbps{1.5};
    double callFps{30.0};
    // Online shooter (Fortnite): 30-40 packets/s upstream, about 30 downstream (Habibi Gharakheili
    // et al., PAM 2022); "a few hundred kbps" at most.
    double gamingHz{30.0};
    double gamingUlHz{35.0};
    uint32_t gamingDlBytes{300};
    uint32_t gamingUlBytes{120};
    double cameraRateMbps{2.0};
    double cameraFps{15.0};
    double keepaliveMeanS{2.0};
    uint32_t keepaliveBytes{120};
    /** Recorded workloads (scripts/home-wifi/workloads); empty keeps the synthetic models above.
     * video-segments.csv replaces the video bitrate range with a real DASH ladder and rate-based
     * adaptation; call-<app>-{dl,ul}.csv and camera-<name>-ul.csv are replayed packet by packet. */
    std::string traceDir;
    std::string callApps{"zoom,teams,meet,webex"}; ///< comma-separated call-<app> traces
    std::string cameraTraces;                     ///< comma-separated camera-<name> traces
    /** Rate-based ABR: highest rung at most this share of the recent download throughput. */
    double videoAbrSafety{0.85};
    double videoStartMbps{2.0}; ///< throughput estimate before the first segment
    /** Calls adapt their encoder rate to receiver reports (loss and queuing delay), as WebRTC
     * congestion control does; false replays the recorded rate open-loop. */
    bool callAdaptive{true};
    double callReportS{1.0};       ///< receiver report interval
    double callMinScale{0.1};      ///< lowest encoder rate, as a share of the recorded rate
    /** Cameras upload their recorded bytes over TCP (as the real cameras do) instead of UDP. */
    bool cameraTcp{true};
};

struct HomeConfig
{
    double simTime{300.0};
    /** Seconds before the first sample; clients associate and traffic starts during warm-up. */
    double warmUp{5.0};
    uint32_t sampleIntervalMs{100};
    /** Period of the shadowing/blockage/wall update for every client link. */
    uint32_t channelUpdateMs{100};

    std::string standard{"80211ax"};
    std::string band{"5GHz"};
    uint32_t channelWidthMhz{20};
    uint32_t spatialStreams{2};
    /** "spectrum" (needed for the waveform interferer) or "yans". */
    std::string phyModel{"spectrum"};
    std::string rateManager{"ns3::MinstrelHtWifiManager"};
    double apTxPowerDbm{20.0};
    double staTxPowerDbm{15.0};
    /** OFDMA at the home AP (round-robin multi-user scheduler): "off", "dl" or "dl-ul". */
    std::string ofdma{"dl"};
    /** A second AP radio at 2.4 GHz (20 MHz). Band steering at association sends dual-band
     * clients whose expected 5 GHz signal is below steerRssiDbm, and single-band devices, to it. */
    bool dualBand{true};
    double steerRssiDbm{-70.0};

    double pathLossExponent{3.0};
    /** Loss at 1 m (dB); 46.7 dB is free space at 5.18 GHz. */
    double referenceLossDb{46.7};
    double wallLossDb{5.0};
    /** Mean distance between interior walls along the AP-client path (m). */
    double wallSpacingM{5.0};
    uint32_t maxWalls{3};
    double shadowingSigmaDb{3.0};
    double shadowingTauS{10.0};
    double blockageRatePerMin{1.0};
    double blockageMeanS{4.0};
    double blockageDepthDb{10.0};
    /** Nakagami-m per-frame fading; 0 disables fading. */
    double nakagamiM{3.0};

    double homeWidthM{18.0};
    double homeDepthM{12.0};
    double minDistanceM{1.5};

    uint32_t clientCount{6};
    std::array<double, kDeviceCount> deviceMix{0.35, 0.25, 0.15, 0.1, 0.15};
    std::array<DeviceProfile, kDeviceCount> devices{};
    std::array<double, kActivityCount> meanDwellS{45, 60, 150, 120, 180, 40, 40, 1e9, 60};
    /** Multiplies every activity dwell time (slower or faster user behavior). */
    double activityTimeScale{1.0};
    /** Multiplies page sizes and video, call and camera rates. */
    double loadScale{1.0};
    TrafficConfig traffic;

    bool churnEnabled{true};
    double meanPresentS{180.0};
    double meanAbsentS{60.0};
    /** Absences must outlast the STA beacon-loss timeout (about 1 s) so both sides disassociate. */
    double minAbsentS{3.0};

    bool mobilityEnabled{false};
    double walkSpeedMps{1.0};
    double walkPauseMeanS{30.0};

    double wanRateMbps{500.0};
    double wanDelayMs{10.0};

    uint32_t neighborBss{1};
    uint32_t neighborStas{2};
    double neighborDistanceM{15.0};
    double neighborWallLossDb{12.0};
    double neighborRateMbps{10.0};
    double neighborApTxPowerDbm{20.0}; ///< neighbor APs; wifi.apTxPowerDbm is the home AP only
    double neighborMeanOnS{20.0};
    double neighborMeanOffS{40.0};

    bool waveformEnabled{false};
    double waveformPowerDbm{10.0};
    double waveformDistanceM{6.0};
    double waveformPeriodMs{16.67};
    double waveformDutyCycle{0.5};
    double waveformMeanOnS{30.0};
    double waveformMeanOffS{90.0};

    /** Directory and file-name prefix for traces. */
    std::string outputPrefix{"home-wifi"};

    HomeConfig();
};

HomeConfig LoadHomeConfig(const std::string& path);

/** Return the trace directory: outDir when given, else results/home-wifi/<prefix>/ under the repo. */
std::string PrepareOutputDirectory(const HomeConfig& cfg, const std::string& outDir);

} // namespace ns3

#endif /* HOME_WIFI_HOME_CONFIG_H */
