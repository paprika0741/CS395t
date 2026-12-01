/*
 * Indoor link model for the home: log-distance loss (installed separately) plus
 * per-node local loss from interior walls, slow shadowing and blockage, and a
 * boundary loss between the home and each neighboring apartment.
 */

#ifndef HOME_WIFI_HOME_CHANNEL_H
#define HOME_WIFI_HOME_CHANNEL_H

#include "home-config.h"

#include "ns3/event-id.h"
#include "ns3/object.h"
#include "ns3/propagation-loss-model.h"
#include "ns3/random-variable-stream.h"

#include <unordered_map>

namespace ns3
{

class MobilityModel;

/**
 * Extra loss between two nodes: local[a] + local[b], plus the boundary loss when they
 * are in different zones (zone 0 is the home, zones 1.. are neighboring apartments).
 * Nodes that were never registered add no loss.
 */
class HomeLossModel : public PropagationLossModel
{
  public:
    static TypeId GetTypeId();

    void SetZone(Ptr<MobilityModel> node, uint32_t zone);
    void SetLocalLoss(Ptr<MobilityModel> node, double lossDb);
    void SetBoundaryLoss(double lossDb);

  private:
    struct NodeLoss
    {
        uint32_t zone{0};
        double localDb{0.0};
    };

    double DoCalcRxPower(double txPowerDbm,
                         Ptr<MobilityModel> a,
                         Ptr<MobilityModel> b) const override;
    int64_t DoAssignStreams(int64_t stream) override;

    std::unordered_map<const MobilityModel*, NodeLoss> m_nodes; ///< Registered nodes.
    double m_boundaryDb{0.0}; ///< Loss between different zones.
};

/**
 * Time-varying local loss of one client: walls crossed on the way to the AP (a function of
 * distance, so walking clients cross walls), an Ornstein-Uhlenbeck shadowing term and
 * Poisson blockage events of fixed depth.
 */
class ClientLinkDynamics : public Object
{
  public:
    static TypeId GetTypeId();

    void Setup(const HomeConfig& cfg,
               Ptr<HomeLossModel> loss,
               Ptr<MobilityModel> client,
               Ptr<MobilityModel> ap,
               int64_t stream);
    /** The client uses the 2.4 GHz radio: 6.5 dB less spreading loss than at 5.18 GHz (free space,
     * 20 log10 of the frequency ratio) and walls attenuating 30% fewer dB. Call before Start. */
    void SetBand24(bool band24);
    /** Draw the initial state and begin periodic updates. */
    void Start();

    double GetLocalLossDb() const;
    double GetDistanceM() const;
    uint32_t GetWalls() const;
    bool IsBlocked() const;

  private:
    void Update();
    void Apply();

    double m_wallLossDb{0.0};
    double m_wallSpacingM{1.0};
    uint32_t m_maxWalls{0};
    double m_sigmaDb{0.0};
    double m_tauS{1.0};
    double m_blockageRatePerS{0.0};
    double m_blockageDepthDb{0.0};
    Time m_period;

    Ptr<HomeLossModel> m_loss;
    Ptr<MobilityModel> m_client;
    Ptr<MobilityModel> m_ap;
    Ptr<NormalRandomVariable> m_normal;
    Ptr<UniformRandomVariable> m_uniform;
    Ptr<ExponentialRandomVariable> m_blockageLength;

    double m_wallOffset{0.0}; ///< Fixed per-client fraction of a wall, so equal distances differ.
    double m_bandGainDb{0.0}; ///< Lower path loss of the 2.4 GHz band, applied to the link only.
    double m_wallScale{1.0};  ///< Wall loss scale of the band.
    double m_shadowDb{0.0};   ///< Current shadowing term.
    Time m_blockedUntil;      ///< End of the current blockage, if any.
    EventId m_event;          ///< Next update.
};

} // namespace ns3

#endif /* HOME_WIFI_HOME_CHANNEL_H */
