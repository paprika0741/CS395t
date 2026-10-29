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
};
constexpr std::size_t kActivityCount = 8;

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
};

/** Per-activity traffic shapes. Rates and sizes are scaled by HomeConfig::loadScale. */
struct TrafficConfig
{
    double webPageMedianKb{1200.0};
    double webPageSigma{1.0};
    double webPageMaxKb{20000.0};
    double webThinkMeanS{6.0};
    double videoMinMbps{2.0};
    double videoMaxMbps{12.0};
    double videoSegmentS{4.0};
    double videoBufferS{20.0};
    double callRateMbps{1.5};
    double callFps{30.0};
    double gamingHz{60.0};
    uint32_t gamingDlBytes{300};
    uint32_t gamingUlBytes{120};
    double cameraRateMbps{2.0};
    double cameraFps{15.0};
    double keepaliveMeanS{2.0};
    uint32_t keepaliveBytes{120};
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
    std::array<double, kActivityCount> meanDwellS{45, 60, 150, 120, 180, 40, 40, 1e9};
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
