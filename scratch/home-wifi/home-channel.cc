#include "home-channel.h"

#include "ns3/double.h"
#include "ns3/mobility-model.h"
#include "ns3/simulator.h"

#include <algorithm>
#include <cmath>

namespace ns3
{

NS_OBJECT_ENSURE_REGISTERED(HomeLossModel);
NS_OBJECT_ENSURE_REGISTERED(ClientLinkDynamics);

TypeId
HomeLossModel::GetTypeId()
{
    static TypeId tid = TypeId("ns3::HomeLossModel")
                            .SetParent<PropagationLossModel>()
                            .SetGroupName("Propagation")
                            .AddConstructor<HomeLossModel>();
    return tid;
}

void
HomeLossModel::SetZone(Ptr<MobilityModel> node, uint32_t zone)
{
    m_nodes[PeekPointer(node)].zone = zone;
}

void
HomeLossModel::SetLocalLoss(Ptr<MobilityModel> node, double lossDb)
{
    m_nodes[PeekPointer(node)].localDb = lossDb;
}

void
HomeLossModel::SetBoundaryLoss(double lossDb)
{
    m_boundaryDb = lossDb;
}

/** Subtract both endpoints' local loss and the boundary loss when the zones differ. */
double
HomeLossModel::DoCalcRxPower(double txPowerDbm, Ptr<MobilityModel> a, Ptr<MobilityModel> b) const
{
    const auto ia = m_nodes.find(PeekPointer(a));
    const auto ib = m_nodes.find(PeekPointer(b));
    const NodeLoss na = ia == m_nodes.end() ? NodeLoss{} : ia->second;
    const NodeLoss nb = ib == m_nodes.end() ? NodeLoss{} : ib->second;
    const double boundary = na.zone != nb.zone ? m_boundaryDb : 0.0;
    return txPowerDbm - na.localDb - nb.localDb - boundary;
}

int64_t
HomeLossModel::DoAssignStreams(int64_t stream)
{
    return 0;
}

TypeId
ClientLinkDynamics::GetTypeId()
{
    static TypeId tid = TypeId("ns3::ClientLinkDynamics").SetParent<Object>().SetGroupName("HomeWifi");
    return tid;
}

/** Copy the channel knobs and create this client's random streams. */
void
ClientLinkDynamics::Setup(const HomeConfig& cfg,
                          Ptr<HomeLossModel> loss,
                          Ptr<MobilityModel> client,
                          Ptr<MobilityModel> ap,
                          int64_t stream)
{
    m_wallLossDb = cfg.wallLossDb;
    m_wallSpacingM = cfg.wallSpacingM;
    m_maxWalls = cfg.maxWalls;
    m_sigmaDb = cfg.shadowingSigmaDb;
    m_tauS = cfg.shadowingTauS;
    m_blockageRatePerS = cfg.blockageRatePerMin / 60.0;
    m_blockageDepthDb = cfg.blockageDepthDb;
    m_period = MilliSeconds(cfg.channelUpdateMs);
    m_loss = loss;
    m_client = client;
    m_ap = ap;
    m_normal = CreateObject<NormalRandomVariable>();
    m_normal->SetStream(stream);
    m_uniform = CreateObject<UniformRandomVariable>();
    m_uniform->SetStream(stream + 1);
    m_blockageLength = CreateObject<ExponentialRandomVariable>();
    m_blockageLength->SetAttribute("Mean", DoubleValue(cfg.blockageMeanS));
    m_blockageLength->SetStream(stream + 2);
}

void
ClientLinkDynamics::SetBand24(bool band24)
{
    m_bandGainDb = band24 ? 20.0 * std::log10(5180.0 / 2437.0) : 0.0;
    m_wallScale = band24 ? 0.7 : 1.0;
}

/** Draw the wall offset and stationary shadowing value, then apply and schedule updates. */
void
ClientLinkDynamics::Start()
{
    m_wallOffset = m_uniform->GetValue();
    m_shadowDb = m_sigmaDb * m_normal->GetValue();
    Apply();
    m_event = Simulator::Schedule(m_period, &ClientLinkDynamics::Update, this);
}

/** Advance the shadowing process and blockage state by one period. */
void
ClientLinkDynamics::Update()
{
    const double dt = m_period.GetSeconds();
    const double rho = std::exp(-dt / m_tauS);
    m_shadowDb = rho * m_shadowDb + m_sigmaDb * std::sqrt(1.0 - rho * rho) * m_normal->GetValue();
    if (!IsBlocked() && m_uniform->GetValue() < 1.0 - std::exp(-m_blockageRatePerS * dt))
    {
        m_blockedUntil = Simulator::Now() + Seconds(m_blockageLength->GetValue());
    }
    Apply();
    m_event = Simulator::Schedule(m_period, &ClientLinkDynamics::Update, this);
}

void
ClientLinkDynamics::Apply()
{
    m_loss->SetLocalLoss(m_client, GetLocalLossDb() - m_bandGainDb);
}

double
ClientLinkDynamics::GetLocalLossDb() const
{
    return GetWalls() * m_wallLossDb * m_wallScale + m_shadowDb + (IsBlocked() ? m_blockageDepthDb : 0.0);
}

double
ClientLinkDynamics::GetDistanceM() const
{
    return m_client->GetDistanceFrom(m_ap);
}

uint32_t
ClientLinkDynamics::GetWalls() const
{
    const double walls = std::floor(GetDistanceM() / m_wallSpacingM + m_wallOffset);
    return std::min(m_maxWalls, static_cast<uint32_t>(walls));
}

bool
ClientLinkDynamics::IsBlocked() const
{
    return Simulator::Now() < m_blockedUntil;
}

} // namespace ns3
