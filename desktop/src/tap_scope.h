#pragma once

#include <QColor>
#include <QPointF>
#include <QQuickPaintedItem>
#include <QSocketNotifier>
#include <QTimer>

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

// Native QPainter 4-depth residual oscilloscope, 64-bin spectrum, and interactive 3D Latent Sphere.
// Binds directly to lechaton-serve's AF_UNIX SOCK_DGRAM ITAP/ITOK socket, decodes live 4-depth
// competing predictions via a compact QTPL tap-lens sidecar for the Embedded Vocabulary Space Path,
// and forwards full 4-depth FP32 residual tensors [4 * 3072] to XenobraneFlightItem!
class TapScopeItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QString socketPath READ socketPath WRITE setSocketPath NOTIFY socketPathChanged)
    Q_PROPERTY(QString tapLensPath READ tapLensPath WRITE setTapLensPath NOTIFY tapLensChanged)
    Q_PROPERTY(QString vocabPath READ vocabPath WRITE setVocabPath NOTIFY vocabChanged)
    Q_PROPERTY(bool tapLensActive READ tapLensActive NOTIFY tapLensChanged)
    Q_PROPERTY(int traceLength READ traceLength NOTIFY traceChanged)
    Q_PROPERTY(QColor accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(QString phase READ phase NOTIFY telemetryChanged)
    Q_PROPERTY(double tokPerSec READ tokPerSec NOTIFY telemetryChanged)
    Q_PROPERTY(double specRatio READ specRatio NOTIFY telemetryChanged)
    Q_PROPERTY(double depthDrift READ depthDrift NOTIFY telemetryChanged)
    Q_PROPERTY(double latentVelocity READ latentVelocity NOTIFY telemetryChanged)
    Q_PROPERTY(double entropyD3 READ entropyD3 NOTIFY telemetryChanged)
    Q_PROPERTY(int position READ position NOTIFY telemetryChanged)
    Q_PROPERTY(int specAccepted READ specAccepted NOTIFY telemetryChanged)
    Q_PROPERTY(int specWidth READ specWidth NOTIFY telemetryChanged)
    Q_PROPERTY(quint64 packetsTotal READ packetsTotal NOTIFY telemetryChanged)
    Q_PROPERTY(bool inThinkingPhase READ inThinkingPhase NOTIFY telemetryChanged)

public:
    struct Sample {
        std::array<float, 4> rms{};
        float drift = 0.f;
        float vel = 0.f;
        float x = 0.f, y = 0.f, z = 0.f;
        int pos = 0;
    };

    struct DepthPred {
        int topId = -1;
        QString topTok;
        float topProb = 0.f;
        QString altTok;
        float altProb = 0.f;
        float entropy = 0.f;
    };

    struct RaceCandidate {
        int id = -1;
        QString tok;
        std::array<float, 4> probs{};
    };

    struct DepthSnapshot {
        std::array<DepthPred, 4> preds{};
        std::array<std::array<float, 3>, 4> depthPos{};
        std::array<float, 3> targetPos{};
        std::vector<RaceCandidate> race;
        int convergeDepth = 3;
        float entropyD3 = 0.f;
        bool inThinking = false;
        bool hasDepthPos = false;
        int pos = 0;
    };

    explicit TapScopeItem(QQuickItem *parent = nullptr);
    ~TapScopeItem() override;

    void paint(QPainter *painter) override;

    QString socketPath() const { return m_socketPath; }
    void setSocketPath(const QString &path);

    QString tapLensPath() const { return m_tapLensPath; }
    void setTapLensPath(const QString &path);

    QString vocabPath() const { return m_vocabPath; }
    void setVocabPath(const QString &path);

    bool tapLensActive() const { return m_tapLensActive; }
    int traceLength() const { return static_cast<int>(m_depthHistory.size()); }
    quint64 traceRevision() const { return m_traceRevision; }

    QColor accentColor() const { return m_accent; }
    void setAccentColor(const QColor &c);

    QString phase() const { return m_phase; }
    double tokPerSec() const { return m_tokPerSec; }
    double specRatio() const { return m_specRatio; }
    double depthDrift() const { return m_depthDrift; }
    double latentVelocity() const { return m_latentVelocity; }
    double entropyD3() const { return m_entropyD3; }
    int position() const { return m_pos; }
    int specAccepted() const { return m_specAccepted; }
    int specWidth() const { return m_specWidth; }
    quint64 packetsTotal() const { return m_packetsTotal; }
    bool inThinkingPhase() const { return m_inThinking; }

    Q_INVOKABLE void clearHistory();
    Q_INVOKABLE void clearTrace();

    // Read-only accessors for SpaceViewerItem & XenobraneFlightItem
    const std::deque<Sample> &samples() const { return m_samples; }
    const std::deque<DepthSnapshot> &depthHistory() const { return m_depthHistory; }
    const std::array<DepthPred, 4> &latestDepthPreds() const { return m_depthPreds; }
    QString resolveTokenText(int tokenId) const;

signals:
    void socketPathChanged();
    void tapLensChanged();
    void vocabChanged();
    void traceChanged();
    void accentColorChanged();
    void telemetryChanged();

    // Emitted synchronously on every live ITAP packet for XenobraneFlightItem!
    void xenobraneTapReady(const std::vector<float> &tapsNxH, int numTaps, int hiddenDim,
                           int tokenId, const QString &tokText, int pos,
                           bool inThinking, bool isPrefill);

protected:
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    struct TapLensBundle;
    struct TekkenVocab;

    void bindSocket();
    void closeSocket();
    void onSocketReadable();
    void handleItap(const std::uint8_t *data, std::size_t len);
    void handleItok(const std::uint8_t *data, std::size_t len);
    void decodeTapLensAsync(const std::uint16_t *raw, int H, int pos, int tokId, bool inThinking);
    void appendLiveToken(int tokenId, int pos, bool inThinking);

    QString m_socketPath;
    QString m_boundPath;
    std::uint64_t m_boundDev = 0;
    std::uint64_t m_boundIno = 0;
    int m_socketCheckTicks = 0;

    QString m_tapLensPath;
    bool m_tapLensActive = false;
    std::shared_ptr<const TapLensBundle> m_tapLens;
    std::shared_ptr<std::atomic<bool>> m_tapLensBusy = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> m_tapLensLoading = std::make_shared<std::atomic<bool>>(false);

    QString m_vocabPath;
    std::shared_ptr<const TekkenVocab> m_vocab;
    std::shared_ptr<std::atomic<bool>> m_vocabLoading = std::make_shared<std::atomic<bool>>(false);

    std::array<DepthPred, 4> m_depthPreds{};
    std::deque<DepthSnapshot> m_depthHistory;
    quint64 m_traceRevision = 0;
    bool m_exactStream = false;
    bool m_traceResetPending = false;
    int m_lastTracePos = -1;
    static constexpr std::size_t kMaxDepthHistory = 256;

    QColor m_accent = QColor("#cf3c4e");
    int m_fd = -1;
    std::unique_ptr<QSocketNotifier> m_notifier;
    QTimer m_repaintTimer;

    QString m_phase = "IDLE";
    double m_tokPerSec = 0.0;
    double m_specRatio = 1.0;
    double m_depthDrift = 0.0;
    double m_latentVelocity = 0.0;
    double m_entropyD3 = 0.0;
    int m_pos = 0;
    int m_specAccepted = 0;
    int m_specWidth = 0;
    quint64 m_packetsTotal = 0;
    std::uint64_t m_lastDecodeUs = 0;
    bool m_inThinking = false;
    int m_thinkStartId = 34;  // Tekken v15 [THINK]
    int m_thinkEndId = 35;    // Tekken v15 [/THINK]

    std::deque<Sample> m_samples;
    std::vector<float> m_prevFinal;
    std::vector<std::uint8_t> m_recvBuf;
    std::vector<float> m_trigCos;
    std::vector<float> m_trigSin;
    std::vector<float> m_trigCos3;
    std::array<float, 64> m_spectrum{};
    std::array<float, 64> m_spectrumPeak{};

    bool m_inBurst = false;
    bool m_telemetryDirty = false;
    bool m_traceDirty = false;
    bool m_dirty = false;
    bool m_dragging = false;
    QPointF m_lastMouse;
    double m_yaw = 0.45;
    double m_pitch = 0.25;
    double m_zoom = 1.0;
};
