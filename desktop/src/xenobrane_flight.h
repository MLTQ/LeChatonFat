#pragma once

#include <QColor>
#include <QImage>
#include <QPointF>
#include <QPointer>
#include <QQuickPaintedItem>
#include <QString>
#include <QTimer>
#include <QVariantList>
#include <QVector>

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "tap_scope.h"

// Native 60 FPS C++20 Live Neural Activation fMRI & Thought-Flight Monitor (`Xenobrane`).
// Projects live per-token, 4-depth residual activations (D0=L9, D1=L19, D2=L29, D3=L39) from
// LeChatonFat (NemoChonk-Nano-95B) through closed-form Plato's Key operators W_PK[0..3] into the
// frozen 6-Family Frontier Xenobrane (1,000 concepts x 64-D), rendering:
//   - Z-buffered Phong-shaded 3D fMRI terrain (Deep Navy -> Cyan -> Gold -> Hot Magenta peaks)
//   - Smooth Flat Map <-> 3D Planet spherical morph + 3 camera presets + drag orbit + zoom
//   - Frozen 6-Family Xenobrane Cyan Continent Wireframe
//   - Gold Token-by-Token Thought-Flight Ribbon + pulsing spacecraft beacon
//   - Violet Depth-Orbit Spiral (D0 Early -> D1 Mid -> D2 Deep -> D3 Readout)
//   - Non-overlapping Hot Concept Callouts + Top-10 Live Neuralese Mind Reader
class XenobraneFlightItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(TapScopeItem *source READ source WRITE setSource NOTIFY sourceChanged)
    Q_PROPERTY(QString packPath READ packPath WRITE setPackPath NOTIFY packPathChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)

    Q_PROPERTY(bool loaded READ loaded NOTIFY packChanged)
    Q_PROPERTY(bool isLiveFit READ isLiveFit NOTIFY packChanged)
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
    Q_PROPERTY(bool showRibbon READ showRibbon WRITE setShowRibbon NOTIFY viewChanged)
    Q_PROPERTY(bool showOrbit READ showOrbit WRITE setShowOrbit NOTIFY viewChanged)
    Q_PROPERTY(bool showWire READ showWire WRITE setShowWire NOTIFY viewChanged)
    Q_PROPERTY(bool autoSpin READ autoSpin WRITE setAutoSpin NOTIFY viewChanged)
    Q_PROPERTY(bool liveFollow READ liveFollow WRITE setLiveFollow NOTIFY flightChanged)
    Q_PROPERTY(bool loopPlayback READ loopPlayback WRITE setLoopPlayback NOTIFY viewChanged)

    Q_PROPERTY(bool playingFlight READ playingFlight NOTIFY flightChanged)
    Q_PROPERTY(bool playingOrbit READ playingOrbit NOTIFY flightChanged)
    Q_PROPERTY(double playT READ playT WRITE setPlayT NOTIFY flightChanged)
    Q_PROPERTY(int tokenCount READ tokenCount NOTIFY flightChanged)
    Q_PROPERTY(QString hudTitle READ hudTitle NOTIFY flightChanged)
    Q_PROPERTY(QString stepLabel READ stepLabel NOTIFY flightChanged)
    Q_PROPERTY(QVariantList topConcepts READ topConcepts NOTIFY flightChanged)
    Q_PROPERTY(QVariantList flightTokens READ flightTokens NOTIFY flightChanged)
    Q_PROPERTY(QString hoverText READ hoverText NOTIFY hoverChanged)

public:
    explicit XenobraneFlightItem(QQuickItem *parent = nullptr);
    ~XenobraneFlightItem() override;

    void paint(QPainter *painter) override;

    TapScopeItem *source() const { return m_source.data(); }
    void setSource(TapScopeItem *src);

    QString packPath() const { return m_packPath; }
    void setPackPath(const QString &path);

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    bool loaded() const { return m_pack != nullptr; }
    bool isLiveFit() const;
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

    bool showRibbon() const { return m_showRibbon; }
    void setShowRibbon(bool v);

    bool showOrbit() const { return m_showOrbit; }
    void setShowOrbit(bool v);

    bool showWire() const { return m_showWire; }
    void setShowWire(bool v);

    bool autoSpin() const { return m_autoSpin; }
    void setAutoSpin(bool v);

    bool liveFollow() const { return m_liveFollow; }
    void setLiveFollow(bool v);

    bool loopPlayback() const { return m_loopPlayback; }
    void setLoopPlayback(bool v);

    bool playingFlight() const { return m_playingFlight; }
    bool playingOrbit() const { return m_playingOrbit; }
    double playT() const { return m_playT; }
    void setPlayT(double v);

    int tokenCount() const { return static_cast<int>(m_steps.size()); }
    QString hudTitle() const { return m_hudTitle; }
    QString stepLabel() const { return m_stepLabel; }
    QVariantList topConcepts() const { return m_topConcepts; }
    QVariantList flightTokens() const { return m_flightTokens; }
    QString hoverText() const { return m_hoverText; }

    Q_INVOKABLE void reloadPack();
    Q_INVOKABLE void toggleWrapGlobe();
    Q_INVOKABLE void setCameraPreset(const QString &preset);
    Q_INVOKABLE void togglePlayFlight();
    Q_INVOKABLE void togglePlayOrbit();
    Q_INVOKABLE void jumpToToken(int idx);
    Q_INVOKABLE void clearFlight();

    // Direct ingestion slot for live 4-depth taps [4 * H] FP32 from TapScopeItem
    void ingestLiveTap(const std::vector<float> &taps4xH, int hiddenDim, int tokenId,
                       const QString &tokText, int pos, bool inThinking, bool isPrefill);

signals:
    void sourceChanged();
    void packPathChanged();
    void accentColorChanged();
    void packChanged();
    void viewChanged();
    void flightChanged();
    void hoverChanged();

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
    static constexpr int kLowLon = 60;
    static constexpr int kLowLat = 30;
    static constexpr int kBLon = 36;
    static constexpr int kBLat = 18;
    static constexpr int kMaxSteps = 512;

    struct ConceptMeta {
        QString name;
        QString fullName;
        QString domain;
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
        std::array<int, 4> tapBlocks{9, 19, 29, 39};
        std::array<float, 4> probeCos{0.f, 0.f, 0.f, 0.f};

        std::vector<ConceptMeta> concepts;
        std::vector<float> lon;       // [C]
        std::vector<float> lat;       // [C]
        std::vector<float> canopyH;   // [C]
        std::vector<float> cU3;       // [C * 3]
        std::vector<float> uXeno;     // [C * K]
        std::vector<float> muX;       // [4 * H]
        std::vector<float> wPk;       // [4 * H * K]
        std::vector<float> muT;       // [4 * K]
        std::vector<std::vector<int>> bins;  // [kBLon * kBLat]
    };

    struct FlightStep {
        int tokenId = -1;
        QString tokText;
        int pos = 0;
        bool inThinking = false;
        bool isPrefill = false;
        std::array<std::array<float, 64>, 4> rawZ{};
        std::array<std::array<float, 64>, 4> emaZ{};
        std::array<std::array<float, 3>, 4> pos3{};
    };

    struct HoverPt {
        float sx = 0.f;
        float sy = 0.f;
        int conceptId = -1;
        float cosVal = 0.f;
    };

    void initUnitGrids();
    void loadPackFile();
    void rebuildCanopyGrid();
    void rebuildAllEma();
    void computeAttractorFromZ(const float *z64, float out3[3]) const;
    void syncFrame(bool forceUi);
    void evalAdaptiveField(const std::vector<float> &weights, float deg, std::vector<float> &outFull) const;
    void evalFieldOnGrid(const std::vector<float> &vGrid, int nLon, int nLat,
                         const std::vector<float> &weights, float kappa, std::vector<float> &outArr) const;
    float sampleGrid(const std::vector<float> &grid, float lonN, float latN) const;
    void tickAnimation();
    void rebuildTokenList();

    // 3D math & fast z-buffered rasterizer helpers
    void mapWorldPos(float lonN, float latN, float h, float lift, float wAmt,
                     float &wx, float &wy, float &wz) const;
    void rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const;
    bool projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                   float &sx, float &sy, float &zDepth) const;
    void rasterizeTerrain(int W, int H, float wEase);
    void rasterizeWireframe(int W, int H, float wEase);

    QPointer<TapScopeItem> m_source;
    QString m_packPath;
    QColor m_accent = QColor("#cf3c4e");
    QString m_statusText = "No Xenobrane pack loaded — click FIT LIVE or run tools/fit_xenobrane.py";

    std::shared_ptr<const XenoPack> m_pack;
    std::vector<float> m_vGridLow;   // [kLowLon * kLowLat * 3]
    std::vector<float> m_vGridFull;  // [kNLon * kNLat * 3]
    std::vector<float> m_curZCan;    // [kNGrid]
    std::vector<float> m_curZAct;    // [kNGrid]
    std::vector<float> m_curRes;     // [C]
    std::vector<float> m_rawSims;    // [C]

    std::vector<FlightStep> m_steps;
    int m_lastIngestedPos = -1;
    std::array<float, 3> m_curBeaconU3{1.f, 0.f, 0.f};
    std::vector<int> m_top10;
    std::vector<HoverPt> m_hoverPts;

    // Visual & playback parameters
    double m_wrapTarget = 0.0;
    double m_wrapAmt = 0.0;
    double m_depthT = 3.0;        // 0..3 (D0=L9 -> D3=L39)
    double m_emaBeta = 0.60;
    double m_fmriSharpness = 9.0; // degrees (3..24)
    double m_flightSpeed = 1.0;
    double m_wireBoldness = 1.3;
    bool m_showRibbon = true;
    bool m_showOrbit = true;
    bool m_showWire = true;
    bool m_autoSpin = false;
    bool m_liveFollow = true;
    bool m_loopPlayback = true;
    bool m_playingFlight = false;
    bool m_playingOrbit = false;
    double m_playT = 0.0;

    // Camera state
    double m_yaw = -0.22;
    double m_pitch = 0.76;
    double m_zoom = 1.06;
    bool m_dragging = false;
    QPointF m_lastMouse;

    // Framebuffer & Z-buffer for 60 FPS Phong terrain + wireframe
    QImage m_fb;
    std::vector<float> m_zbuf;
    double m_animSec = 0.0;
    bool m_terrainDirty = true;
    bool m_canopyDirty = true;

    // Exposed UI readouts
    QString m_hudTitle = "Xenobrane Activation Flight · Idle (Start generation to watch live neural fMRI)";
    QString m_stepLabel = "Idle · D3 (Block 39)";
    QVariantList m_topConcepts;
    QVariantList m_flightTokens;
    QString m_hoverText;
    QPointF m_hoverPos{-1.0, -1.0};

    QTimer m_timer;
};
