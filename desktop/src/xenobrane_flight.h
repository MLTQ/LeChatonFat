#pragma once

#include <QColor>
#include <QElapsedTimer>
#include <QHash>
#include <QImage>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QVariantList>
#include <QVector>

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#ifndef DIRECT_XENOBRANE_SOURCE
#include "tap_scope.h"
#endif

// Native 60 FPS C++20 3D Xenobrane Cortical Brane Stack & Thought-Flight Monitor (`Xenobrane`).
// Model-agnostic, arbitrary-depth (numTaps in [1..40]) and C = 1,000..10,000+ concepts:
// Projects live per-token, multi-depth residual activations through closed-form Plato's Key
// operators W_PK[0..numTaps-1] into the frozen Xenobrane manifold (64-D), rendering:
//   - Fast sparse Gaussian kernel regression (64x32 coarse -> bicubic 120x60) for 60 FPS at C=10,000
//   - Full-model Cortical Stack wireframes + scroll-through-layers (wheel & clickable layer tags)
//   - Pixel-exact 3D Active-Brane Hover-to-Focus Spike Inspector (clean unobstructed terrain by default)
//   - Smooth Flat Brane <-> 3D Planet Concentric Cortical Shells morph + Side Stack camera preset
//   - 3D Vertical Depth-Evolution Pillar across all layers + Gold Token Flight Ribbon
//   - Optional 20-Domain Continent Labels & Top-5 Peak Badges + Live 10K Concept Search & ★ Beacon
class XenobraneFlightItem : public QQuickPaintedItem {
    Q_OBJECT
#ifndef DIRECT_XENOBRANE_SOURCE
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)
#endif
    Q_PROPERTY(QString packPath READ packPath WRITE setPackPath NOTIFY packPathChanged)
    Q_PROPERTY(QString decodeEndpoint READ decodeEndpoint WRITE setDecodeEndpoint NOTIFY decodeEndpointChanged)
    Q_PROPERTY(bool selfIeEnabled READ selfIeEnabled WRITE setSelfIeEnabled NOTIFY viewChanged)
    Q_PROPERTY(bool generationBusy READ generationBusy WRITE setGenerationBusy NOTIFY viewChanged)
    Q_PROPERTY(bool peakDecodeBusy READ peakDecodeBusy NOTIFY hoverChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)

    Q_PROPERTY(bool loaded READ loaded NOTIFY packChanged)
    Q_PROPERTY(bool isLiveFit READ isLiveFit NOTIFY packChanged)
    Q_PROPERTY(int numTaps READ numTaps NOTIFY packChanged)
    Q_PROPERTY(int conceptCount READ conceptCount NOTIFY packChanged)
    Q_PROPERTY(QStringList tapLabels READ tapLabels NOTIFY packChanged)
    Q_PROPERTY(QString famTag READ famTag NOTIFY packChanged)
    Q_PROPERTY(QString modeText READ modeText NOTIFY packChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY packChanged)
    Q_PROPERTY(QString probeCosSummary READ probeCosSummary NOTIFY packChanged)

    Q_PROPERTY(bool wrapGlobe READ wrapGlobe WRITE setWrapGlobe NOTIFY viewChanged)
    Q_PROPERTY(double depthT READ depthT WRITE setDepthT NOTIFY flightChanged)
    Q_PROPERTY(double emaBeta READ emaBeta WRITE setEmaBeta NOTIFY viewChanged)
    Q_PROPERTY(double fmriSharpness READ fmriSharpness WRITE setFmriSharpness NOTIFY viewChanged)
    Q_PROPERTY(double flightSpeed READ flightSpeed WRITE setFlightSpeed NOTIFY viewChanged)
    Q_PROPERTY(double wireBoldness READ wireBoldness WRITE setWireBoldness NOTIFY viewChanged)
    Q_PROPERTY(bool showAdjGhosts READ showAdjGhosts WRITE setShowAdjGhosts NOTIFY viewChanged)
    Q_PROPERTY(bool fullStack READ fullStack WRITE setFullStack NOTIFY viewChanged)
    Q_PROPERTY(double stackGap READ stackGap WRITE setStackGap NOTIFY viewChanged)
    Q_PROPERTY(bool showRibbon READ showRibbon WRITE setShowRibbon NOTIFY viewChanged)
    Q_PROPERTY(bool showOrbit READ showOrbit WRITE setShowOrbit NOTIFY viewChanged)
    Q_PROPERTY(bool showWire READ showWire WRITE setShowWire NOTIFY viewChanged)
    Q_PROPERTY(bool showDomainLabels READ showDomainLabels WRITE setShowDomainLabels NOTIFY viewChanged)
    Q_PROPERTY(bool showPeakLabels READ showPeakLabels WRITE setShowPeakLabels NOTIFY viewChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool liveFollow READ liveFollow WRITE setLiveFollow NOTIFY flightChanged)
    Q_PROPERTY(bool loopPlayback READ loopPlayback WRITE setLoopPlayback NOTIFY viewChanged)

    Q_PROPERTY(bool playingFlight READ playingFlight NOTIFY flightChanged)
    Q_PROPERTY(bool playingOrbit READ playingOrbit NOTIFY flightChanged)
    Q_PROPERTY(bool sweepingLayers READ sweepingLayers NOTIFY flightChanged)
    Q_PROPERTY(double playT READ playT WRITE setPlayT NOTIFY flightChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY flightChanged)
    Q_PROPERTY(QString hudTitle READ hudTitle NOTIFY flightChanged)
    Q_PROPERTY(QString stepLabel READ stepLabel NOTIFY flightChanged)
    Q_PROPERTY(QVariantList topConcepts READ topConcepts NOTIFY flightChanged)
    Q_PROPERTY(QVariantList flightTokens READ flightTokens NOTIFY flightTokensChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)
    Q_PROPERTY(QVariantList hoverConcepts READ hoverConcepts NOTIFY hoverChanged)
    Q_PROPERTY(int hoveredConceptId READ hoveredConceptId WRITE setHoveredConceptId NOTIFY hoverChanged)

    Q_PROPERTY(QString searchQuery READ searchQuery WRITE setSearchQuery NOTIFY searchChanged)
    Q_PROPERTY(QVariantList searchResults READ searchResults NOTIFY searchChanged)
    Q_PROPERTY(int pinnedConceptId READ pinnedConceptId WRITE setPinnedConceptId NOTIFY viewChanged)

public:
    static constexpr int kMaxTaps = 40;

    explicit XenobraneFlightItem(QQuickItem *parent = nullptr);
    ~XenobraneFlightItem() override;

    void paint(QPainter *painter) override;

#ifndef DIRECT_XENOBRANE_SOURCE
    TapScopeItem *source() const { return m_source.data(); }
    void setSource(TapScopeItem *src);
#endif

    QString packPath() const { return m_packPath; }
    void setPackPath(const QString &path);

    QString decodeEndpoint() const { return m_decodeEndpoint; }
    void setDecodeEndpoint(const QString &url);

    bool selfIeEnabled() const { return m_selfIeEnabled; }
    void setSelfIeEnabled(bool v);

    bool generationBusy() const { return m_generationBusy; }
    void setGenerationBusy(bool v);

    bool peakDecodeBusy() const { return m_peakReply != nullptr; }

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    bool loaded() const { return m_pack != nullptr; }
    bool isLiveFit() const;
    int numTaps() const;
    int conceptCount() const;
    QStringList tapLabels() const;
    QString famTag() const;
    QString modeText() const;
    QString statusText() const { return m_statusText; }
    QString probeCosSummary() const;

    bool wrapGlobe() const { return m_wrapTarget > 0.5; }
    void setWrapGlobe(bool v);

    double depthT() const { return m_depthT; }
    void setDepthT(double v);

    double emaBeta() const { return m_emaBeta; }
    void setEmaBeta(double v);

    double fmriSharpness() const { return m_fmriSharpness; }
    void setFmriSharpness(double v);

    double flightSpeed() const { return m_flightSpeed; }
    void setFlightSpeed(double v);

    double wireBoldness() const { return m_wireBoldness; }
    void setWireBoldness(double v);

    bool showAdjGhosts() const { return m_showAdjGhosts; }
    void setShowAdjGhosts(bool v);

    bool fullStack() const { return m_fullStack; }
    void setFullStack(bool v);

    double stackGap() const { return m_stackGap; }
    void setStackGap(double v);

    bool showRibbon() const { return m_showRibbon; }
    void setShowRibbon(bool v);

    bool showOrbit() const { return m_showOrbit; }
    void setShowOrbit(bool v);

    bool showWire() const { return m_showWire; }
    void setShowWire(bool v);

    bool showDomainLabels() const { return m_showDomainLabels; }
    void setShowDomainLabels(bool v);

    bool showPeakLabels() const { return m_showPeakLabels; }
    void setShowPeakLabels(bool v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool liveFollow() const { return m_liveFollow; }
    void setLiveFollow(bool v);

    bool loopPlayback() const { return m_loopPlayback; }
    void setLoopPlayback(bool v);

    bool playingFlight() const { return m_playingFlight; }
    bool playingOrbit() const { return m_playingOrbit; }
    bool sweepingLayers() const { return m_sweepingLayers; }
    double playT() const { return m_playT; }
    void setPlayT(double v);

    int tokenCount() const { return static_cast<int>(m_steps.size()); }
    QString hudTitle() const { return m_hudTitle; }
    QString stepLabel() const { return m_stepLabel; }
    QVariantList topConcepts() const { return m_topConcepts; }
    QVariantList flightTokens() const { return m_flightTokens; }
    QString hoverText() const { return m_hoverText; }
    QVariantList hoverConcepts() const { return m_hoverConcepts; }
    int hoveredConceptId() const { return m_sidebarHoverId; }
    void setHoveredConceptId(int conceptId);

    QString searchQuery() const { return m_searchQuery; }
    void setSearchQuery(const QString &query);
    QVariantList searchResults() const { return m_searchResults; }
    int pinnedConceptId() const { return m_pinnedConceptId; }
    void setPinnedConceptId(int conceptId);

    Q_INVOKABLE void reloadPack();
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void stepDepth(double delta);
    Q_INVOKABLE void togglePlayFlight();
    Q_INVOKABLE void togglePlayOrbit();
    Q_INVOKABLE void toggleSweepLayers();
    Q_INVOKABLE void jumpToToken(int idx);
    Q_INVOKABLE void clearFlight();
    Q_INVOKABLE void clearSearch();

public slots:
    // Direct ingestion slot for live multi-depth taps [numTaps * H] FP32
    void ingestLiveTap(const std::vector<float> &tapsNxH, int numTaps, int hiddenDim,
                       int tokenId, const QString &tokText, int pos,
                       bool inThinking, bool isPrefill);

signals:
#ifndef DIRECT_XENOBRANE_SOURCE
    void sourceChanged();
#endif
    void packPathChanged();
    void decodeEndpointChanged();
    void accentColorChanged();
    void packChanged();
    void viewChanged();
    void flightChanged();
    void flightTokensChanged();
    void hoverChanged();
    void searchChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    static constexpr int kNLon = 120;
    static constexpr int kNLat = 60;
    static constexpr int kNGrid = kNLon * kNLat;
    static constexpr int kCoarseLon = 64;
    static constexpr int kCoarseLat = 32;
    static constexpr int kCoarseGrid = kCoarseLon * kCoarseLat;
    static constexpr int kWLon = 40;
    static constexpr int kWLat = 20;
    static constexpr int kMaxSteps = 512;

    struct DomainMeta {
        QString name;
        QColor color;
        float lon = 0.f;
        float lat = 0.f;
    };

    struct ConceptMeta {
        QString name;
        QString fullName;
        QString domain;
        int domainIdx = -1;
        bool isXeno = false;
    };

    struct XenoPack {
        int numConcepts = 0;
        int kDim = 64;
        int numTaps = 4;
        int hiddenDim = 3072;
        bool isLiveFit = false;
        QString famTag;
        QString modeText;
        std::vector<int> tapBlocks;       // [numTaps]
        std::vector<float> probeCos;      // [numTaps]
        QStringList tapLabels;            // [numTaps]
        std::vector<DomainMeta> domains;  // [D]

        std::vector<ConceptMeta> concepts;
        std::vector<float> lon;       // [C]
        std::vector<float> lat;       // [C]
        std::vector<float> canopyH;   // [C]
        std::vector<float> cU3;       // [C * 3]
        std::vector<float> uXeno;     // [C * K]
        std::vector<float> muX;       // [numTaps * H]
        std::vector<float> wPk;       // [numTaps * H * K]
        std::vector<float> muT;       // [numTaps * K]
    };

    struct FlightStep {
        int seq = 0;
        int tokenId = -1;
        QString tokText;
        int pos = 0;
        bool inThinking = false;
        bool isPrefill = false;
        std::vector<std::array<float, 64>> rawZ;        // [numTaps]
        std::vector<std::array<float, 64>> emaZ;        // [numTaps]
        std::vector<std::array<float, 3>> pos3;         // [numTaps]
        std::vector<std::vector<std::uint16_t>> rawH16; // [numTaps][H] unit-normed native residual (FP16)
    };

    struct PeakDecodeEntry {
        QString conceptText;
        QString raw;
        double latencyMs = 0.0;
        bool isSubPeak = false;
        bool isBridged = false;
        bool pending = false;
        bool busy = false;
        bool failed = false;
    };

    struct GhostLayer {
        int layerIdx = -1;
        float yOff = 0.f;
        float hScale = 0.68f;
        int r = 250;
        int g = 122;
        int b = 107;
        int alpha = 140;
        QString label;
        std::vector<float> coarse;  // [kCoarseGrid]
    };

    struct LocalSpikeHit {
        int conceptId = -1;
        float cosVal = 0.f;
        float score = 0.f;
        float height = 0.f;
    };

    struct LayerTagHit {
        QRectF rect;
        int layerIdx = -1;
    };

    void initUnitGrids();
    void loadPackFile();
    void ensureKernel(float deg);
    void evalCoarseField(const std::vector<float> &weights, std::vector<float> &outCoarse) const;
    void sampleZ64(double tVal, double lVal, float outZ[64]) const;
    void evalZ64ToCoarse(const float z64[64], std::vector<float> &outCoarse, bool captureTop10);
    void rebuildCanopyGrid();
    void rebuildAllEma();
    void computeAttractorFromZ(const float *z64, float out3[3]) const;
    void syncFrame(bool forceUi);
    float sampleGrid(const std::vector<float> &grid, float lonN, float latN) const;
    float sampleCoarseGrid(const std::vector<float> &grid, float lonN, float latN) const;
    void tickAnimation();
    void rebuildTokenList();
    void refreshSearchResults();
    void updateSurfaceHover(bool triggerRepaint = true);
    void ensureTapPinv(int tapIdx);
    int semanticAnchorTap() const;
    void clearPeakDecodeState();
    bool isHoverSubPeak(int primaryId, const std::vector<LocalSpikeHit> &cluster, float localSpikeH) const;
    QString makePeakDecodeKey(int stepIdx, int dIdx, int primaryId, bool isSubPeak) const;
    std::vector<float> buildPeakResidualVector(int stepIdx, int dIdx, bool isSubPeak,
                                               const std::vector<LocalSpikeHit> &cluster,
                                               bool *outBridged = nullptr);
    void schedulePeakDecode(int stepIdx, int dIdx, int primaryId, float localSpikeH,
                            const std::vector<LocalSpikeHit> &cluster, bool immediate);
    void firePeakDecodeNow();
    void refreshHoverTextFromPeakCache();
    void drawFocusInspectorCard(QPainter *painter, int W, int H, const QPointF &anchorPt,
                                int primaryId, const std::vector<LocalSpikeHit> &cluster,
                                float localSpikeH, bool fromCanvas);

    // 3D math & fast z-buffered rasterizer helpers
    void mapWorldPos(float lonN, float latN, float h, float yOff, float hScale, float wAmt,
                     float &wx, float &wy, float &wz) const;
    void rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const;
    bool projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                   float &sx, float &sy, float &zDepth) const;
    void rasterizeTerrain(int W, int H, float wEase);
    void rasterizeWireMesh(const std::vector<float> &coarseGrid, float yOff, float hScale,
                           int cr, int cg, int cb, int baseAlpha, float widthScale,
                           bool xRayWhenOccluded, float zBias, int W, int H, float wEase);

#ifndef DIRECT_XENOBRANE_SOURCE
    QPointer<TapScopeItem> m_source;
#endif
    QString m_packPath;
    QString m_decodeEndpoint;
    bool m_selfIeEnabled = true;
    QColor m_accent = QColor("#cf3c4e");
    QString m_statusText = "No Xenobrane pack loaded — click FIT LIVE or run tools/fit_xenobrane.py";

    std::shared_ptr<const XenoPack> m_pack;
    std::vector<float> m_vGridCoarse;  // [kCoarseGrid * 3]

    // Sparse Gaussian splat table (concept -> coarse 64x32 cells) for 60 FPS even at C=10,000
    std::vector<int> m_kernOff;    // [C + 1]
    std::vector<int> m_kernCell;
    std::vector<float> m_kernW;
    std::vector<float> m_kernDen;  // [kCoarseGrid]
    float m_kernSig = -1.f;

    std::vector<float> m_coarseCan;  // [kCoarseGrid]
    std::vector<float> m_coarseAct;  // [kCoarseGrid]
    std::vector<float> m_curZCan;    // [kNGrid]
    std::vector<float> m_curZAct;    // [kNGrid]
    std::vector<float> m_curRes;     // [C]
    std::vector<float> m_rawSims;    // [C] (active layer cosines)
    std::vector<float> m_tmpSims;    // [C] (scratch buffer for ghost layers)
    std::vector<GhostLayer> m_activeGhosts;

    std::deque<FlightStep> m_steps;
    int m_nextStepSeq = 1;
    std::uint64_t m_flightGen = 1;
    int m_lastIngestedPos = -1;
    std::vector<int> m_attrLandmarks;           // <=512 stratified concept indices for fast ribbon attractor
    std::vector<std::vector<float>> m_tapPinv;  // [numTaps][64 * H] lazy ridge pseudoinverse W_PK^+
    bool m_generationBusy = false;
    bool m_liveFrameDirty = false;
    bool m_tokenListDirty = false;
    QElapsedTimer m_lastFrameSyncTimer;
    QElapsedTimer m_lastTokenListTimer;
    std::array<float, 3> m_curBeaconU3{1.f, 0.f, 0.f};
    std::vector<int> m_top10;
    std::vector<LayerTagHit> m_layerTagHits;

    // Visual & playback parameters
    double m_wrapTarget = 0.0;
    double m_wrapAmt = 0.0;
    double m_depthT = 1.0;        // Default D1 (near NemoChonk conceptual peak, not final layer)
    double m_emaBeta = 0.55;
    double m_fmriSharpness = 8.5; // degrees (3..24)
    double m_flightSpeed = 1.0;
    double m_wireBoldness = 1.2;
    bool m_showAdjGhosts = true;
    bool m_fullStack = false;
    double m_stackGap = 0.38;     // 0.08..0.72
    bool m_showRibbon = true;
    bool m_showOrbit = true;
    bool m_showWire = true;
    bool m_showDomainLabels = false;  // Clean active brane by default; hover-to-focus inspects spikes!
    bool m_showPeakLabels = false;    // Optional static Top-5 labels; hover-to-focus inspects any spike!
    bool m_autoSpin = false;
    bool m_liveFollow = true;
    bool m_loopPlayback = true;
    bool m_playingFlight = false;
    bool m_playingOrbit = false;
    bool m_sweepingLayers = false;
    double m_sweepDir = 1.0;
    double m_playT = 0.0;

    // Live concept search & pin state
    QString m_searchQuery;
    QVariantList m_searchResults;
    int m_pinnedConceptId = -1;

    // Camera & mouse interaction state
    double m_yaw = -0.20;
    double m_pitch = 0.44;
    double m_zoom = 0.98;
    bool m_dragging = false;
    bool m_rightDragging = false;
    bool m_dragMoved = false;
    QPointF m_pressPos;
    QPointF m_lastMouse;

    // Framebuffer, cached backdrop, Z-buffer & active-brane surface pick buffer
    QImage m_fb;
    std::vector<std::uint32_t> m_backdrop;
    std::vector<float> m_zbuf;
    std::vector<float> m_pickLon;
    std::vector<float> m_pickLat;
    std::vector<std::uint8_t> m_pickValid;
    double m_animSec = 0.0;
    bool m_fbDirty = true;
    bool m_canopyDirty = true;

    // Active-brane hover-to-focus state
    bool m_hoverActive = false;
    bool m_hoverSurfaceValid = false;
    float m_hoverLon = 0.f;
    float m_hoverLat = 0.f;
    float m_hoverH = 0.f;
    int m_hoveredLayerTag = -1;
    int m_sidebarHoverId = -1;
    std::vector<LocalSpikeHit> m_hoverSpikes;
    QVariantList m_hoverConcepts;
    QString m_hoverText;
    QPointF m_hoverPos{-1.0, -1.0};

    // Exposed UI readouts
    QString m_hudTitle = "Xenobrane Cortical Brane Stack · Idle (Send a prompt to stream live neural fMRI)";
    QString m_stepLabel = "Idle · D1 (L19)";
    QVariantList m_topConcepts;
    QVariantList m_flightTokens;

    // Localized Patchscopes / SelfIE peak decoding state (non-blocking hover dwell + cache)
    static constexpr float kSelfIeSpikeThreshold = 0.35f;
    QNetworkAccessManager m_net;
    QPointer<QNetworkReply> m_peakReply;
    QTimer m_peakDwellTimer;
    QHash<QString, PeakDecodeEntry> m_peakDecodeCache;
    QString m_activePeakKey;
    QString m_dwellTargetKey;
    QString m_inFlightPeakKey;
    int m_pendingPeakStep = -1;
    int m_pendingPeakDepth = 0;
    int m_pendingPeakPrimaryId = -1;
    bool m_pendingPeakSub = false;
    std::vector<LocalSpikeHit> m_pendingPeakCluster;

    QTimer m_timer;
};
