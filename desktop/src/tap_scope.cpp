#include "tap_scope.h"

#include <QByteArray>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMetaObject>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QWheelEvent>

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>

namespace {

constexpr std::uint32_t kTapMagic = 0x50415449u;  // "ITAP"
constexpr std::uint32_t kTokMagic = 0x4B4F5449u;  // "ITOK"

struct TapHeaderV1 {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t phase;
    std::uint16_t num_taps;
    std::uint16_t hidden_dim;
    std::uint32_t seq;
    std::int32_t token_id;
    std::int32_t pos;
    std::uint16_t spec_accepted;
    std::uint16_t spec_width;
    std::uint32_t reserved;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapHeaderV1) == 40);

struct TapTokenHeaderV1 {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t phase;
    std::uint16_t num_tokens;
    std::uint16_t reserved;
    std::int32_t pos;
    std::uint64_t timestamp_us;
};
static_assert(sizeof(TapTokenHeaderV1) == 24);

inline float bf16_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 rotate3(const Vec3 &v, double yaw, double pitch) {
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double yx = v.x * cy - v.z * sy;
    const double yy = v.y;
    const double yz = v.x * sy + v.z * cy;
    const double sx = std::sin(pitch), cx = std::cos(pitch);
    return {yx, yy * cx - yz * sx, yy * sx + yz * cx};
}

inline bool project3(double cx, double cy, double rad, const Vec3 &p, QPointF &out, double &depthOut) {
    const double depth = p.z + 2.7;
    if (depth <= 0.15) return false;
    const double scale = (rad * 2.38) / depth;
    out = QPointF(cx + p.x * scale, cy + p.y * scale * 0.94);
    depthOut = depth;
    return true;
}

inline QString sanitizeTapToken(const QString &s) {
    QString out = s;
    out.replace('\n', QString::fromUtf8("↵"));
    out.replace('\r', "");
    out.replace('\t', QString::fromUtf8("⇥"));
    return out;
}

inline void projectOutUnit(std::vector<float> &v, const float *unitDir) {
    if (!unitDir) return;
    double dot = 0.0, norm2 = 0.0;
    const std::size_t n = v.size();
    for (std::size_t i = 0; i < n; ++i) {
        dot += double(v[i]) * double(unitDir[i]);
        norm2 += double(unitDir[i]) * double(unitDir[i]);
    }
    if (norm2 < 1e-12) return;
    const float sc = static_cast<float>(dot / norm2);
    for (std::size_t i = 0; i < n; ++i) v[i] -= sc * unitDir[i];
}

inline void rmsNormalizeVec(std::vector<float> &v, float targetRms) {
    if (v.empty() || targetRms <= 0.f) return;
    double ss = 0.0;
    for (float x : v) ss += double(x) * double(x);
    const double rms = std::sqrt(ss / double(v.size()) + 1e-12);
    const float sc = static_cast<float>(double(targetRms) / rms);
    for (float &x : v) x *= sc;
}

}  // namespace

struct TapScopeItem::TekkenVocab {
    std::vector<QString> tokens;
    int thinkStartId = 34;
    int thinkEndId = 35;

    bool loadTekkenJson(const QString &path) {
        QFile f(path);
        if (!f.open(QIODevice::ReadOnly)) return false;
        const QJsonDocument doc = QJsonDocument::fromJson(f.readAll());
        if (!doc.isObject()) return false;
        const QJsonObject root = doc.object();
        const QJsonObject cfg = root.value("config").toObject();
        const int numSpecial = cfg.value("default_num_special_tokens").toInt(1000);
        const int vocabSize = cfg.value("default_vocab_size").toInt(262144);
        tokens.assign(static_cast<std::size_t>(std::max(vocabSize, numSpecial)), QString());

        const QJsonArray specials = root.value("special_tokens").toArray();
        for (const auto &v : specials) {
            const auto o = v.toObject();
            const int rank = o.value("rank").toInt(-1);
            const QString s = o.value("token_str").toString();
            if (rank >= 0 && rank < int(tokens.size())) {
                tokens[static_cast<std::size_t>(rank)] = s;
                if (s == "[THINK]") thinkStartId = rank;
                else if (s == "[/THINK]") thinkEndId = rank;
            }
        }
        const QJsonArray vocab = root.value("vocab").toArray();
        for (const auto &v : vocab) {
            const auto o = v.toObject();
            const int rank = o.value("rank").toInt(-1);
            const int id = numSpecial + rank;
            if (id < 0 || id >= int(tokens.size())) continue;
            const QByteArray raw = QByteArray::fromBase64(o.value("token_bytes").toString().toLatin1());
            tokens[static_cast<std::size_t>(id)] = QString::fromUtf8(raw);
        }
        return true;
    }
};

struct TapScopeItem::TapLensBundle {
    int H = 0;
    int V_scan = 0;
    bool hasR = false;
    bool hasRHub = false;
    std::array<int, 4> tapLayers{};
    float finalRms = 1.0f;
    float cloudScale = 1.0f;
    std::vector<float> Q3;
    std::vector<int> topIds;
    std::vector<float> WTop;
    std::vector<float> JR;
    std::vector<float> rHub;
    std::vector<std::uint32_t> tokOffs;
    std::string tokBlob;
    std::unordered_map<int, int> idToRow;

    QString tokenAtRow(int row) const {
        if (row < 0 || row >= V_scan) return {};
        const std::uint32_t a = tokOffs[static_cast<std::size_t>(row)];
        const std::uint32_t b = tokOffs[static_cast<std::size_t>(row) + 1];
        return QString::fromUtf8(tokBlob.data() + a, int(b - a));
    }

    QString tokenForId(int id) const {
        auto it = idToRow.find(id);
        if (it == idToRow.end()) return {};
        return tokenAtRow(it->second);
    }

    std::array<float, 3> projectUnitQ3(const float *vec) const {
        double n2 = 0.0;
        for (int c = 0; c < H; ++c) n2 += double(vec[c]) * double(vec[c]);
        const double inv = 1.0 / (std::sqrt(n2) + 1e-8);
        std::array<float, 3> out{};
        for (int k = 0; k < 3; ++k) {
            const float *qk = Q3.data() + std::size_t(k) * H;
            double d = 0.0;
            for (int c = 0; c < H; ++c) d += double(qk[c]) * double(vec[c]);
            out[static_cast<std::size_t>(k)] = static_cast<float>(d * inv * double(cloudScale));
        }
        return out;
    }

    bool loadFile(const QString &path) {
        QFile f(path);
        if (!f.open(QIODevice::ReadOnly)) return false;
        struct Header {
            char magic[4];
            std::uint32_t version, hidden, vScan, numTaps, hasR, tokBlobLen, flags;
        } hdr{};
        if (f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) != sizeof(hdr)) return false;
        if (std::memcmp(hdr.magic, "QTPL", 4) != 0 || hdr.version != 1) return false;
        if (hdr.hidden == 0 || hdr.vScan == 0 || hdr.numTaps != 4) return false;

        H = int(hdr.hidden);
        V_scan = int(hdr.vScan);
        hasR = (hdr.hasR != 0);
        hasRHub = hasR && ((hdr.flags & 1u) != 0u);

        auto rd = [&](void *dst, std::size_t bytes) -> bool {
            return bytes == 0 || f.read(reinterpret_cast<char *>(dst), qint64(bytes)) == qint64(bytes);
        };

        std::array<std::int32_t, 4> tl{};
        float frms = 1.0f, csc = 1.0f;
        if (!rd(tl.data(), sizeof(tl)) || !rd(&frms, sizeof(frms)) || !rd(&csc, sizeof(csc)))
            return false;
        for (int d = 0; d < 4; ++d) tapLayers[static_cast<std::size_t>(d)] = int(tl[static_cast<std::size_t>(d)]);
        finalRms = frms;
        cloudScale = csc;

        Q3.resize(std::size_t(3) * H);
        if (!rd(Q3.data(), Q3.size() * sizeof(float))) return false;

        std::vector<std::uint32_t> idsU32(static_cast<std::size_t>(V_scan));
        if (!rd(idsU32.data(), idsU32.size() * sizeof(std::uint32_t))) return false;
        topIds.resize(static_cast<std::size_t>(V_scan));
        idToRow.reserve(static_cast<std::size_t>(V_scan) * 2);
        for (int i = 0; i < V_scan; ++i) {
            topIds[static_cast<std::size_t>(i)] = int(idsU32[static_cast<std::size_t>(i)]);
            idToRow[topIds[static_cast<std::size_t>(i)]] = i;
        }

        {
            std::vector<std::uint16_t> wbf(std::size_t(V_scan) * H);
            if (!rd(wbf.data(), wbf.size() * sizeof(std::uint16_t))) return false;
            WTop.resize(wbf.size());
            for (std::size_t i = 0; i < wbf.size(); ++i) WTop[i] = bf16_to_f32(wbf[i]);
        }

        if (hasR) {
            std::vector<std::uint16_t> jbf(std::size_t(4) * H * H);
            if (!rd(jbf.data(), jbf.size() * sizeof(std::uint16_t))) return false;
            JR.resize(jbf.size());
            for (std::size_t i = 0; i < jbf.size(); ++i) JR[i] = bf16_to_f32(jbf[i]);
            if (hasRHub) {
                rHub.resize(std::size_t(4) * H);
                if (!rd(rHub.data(), rHub.size() * sizeof(float))) return false;
            }
        }

        tokOffs.resize(static_cast<std::size_t>(V_scan) + 1);
        tokBlob.resize(hdr.tokBlobLen);
        if (!rd(tokOffs.data(), tokOffs.size() * sizeof(std::uint32_t))) return false;
        if (!rd(tokBlob.data(), tokBlob.size())) return false;
        if (tokOffs[static_cast<std::size_t>(V_scan)] > hdr.tokBlobLen) return false;
        return true;
    }
};

TapScopeItem::TapScopeItem(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton);
    setAntialiasing(true);
    setRenderTarget(QQuickPaintedItem::Image);

    m_repaintTimer.setInterval(33);
    connect(&m_repaintTimer, &QTimer::timeout, this, [this] {
        for (float &pk : m_spectrumPeak) pk *= 0.94f;
        if (!m_dragging) m_yaw += 0.005;
        if (!m_socketPath.isEmpty() && ++m_socketCheckTicks >= 60) {
            m_socketCheckTicks = 0;
            struct stat st{};
            const QByteArray p = m_socketPath.toUtf8();
            if (m_fd < 0 || ::lstat(p.constData(), &st) != 0) {
                closeSocket();
                bindSocket();
            }
        }
        if (m_telemetryDirty) {
            m_telemetryDirty = false;
            emit telemetryChanged();
        }
        if (m_traceDirty) {
            m_traceDirty = false;
            emit traceChanged();
        }
        if (isVisible() && (m_dirty || !m_samples.empty())) {
            m_dirty = false;
            update();
        }
    });
    m_repaintTimer.start();
}

TapScopeItem::~TapScopeItem() {
    closeSocket();
}

void TapScopeItem::setSocketPath(const QString &path) {
    if (m_socketPath == path) return;
    m_socketPath = path;
    closeSocket();
    bindSocket();
    emit socketPathChanged();
}

void TapScopeItem::setTapLensPath(const QString &path) {
    if (m_tapLensPath == path) return;
    m_tapLensPath = path;
    emit tapLensChanged();
    if (path.isEmpty() || !QFileInfo::exists(path)) {
        m_tapLens.reset();
        m_tapLensActive = false;
        emit tapLensChanged();
        return;
    }
    if (m_tapLensLoading->exchange(true)) return;
    QPointer<TapScopeItem> self(this);
    auto loadFlag = m_tapLensLoading;
    std::thread([self, loadFlag, path]() {
        auto bundle = std::make_shared<TapLensBundle>();
        const bool ok = bundle->loadFile(path);
        loadFlag->store(false);
        if (!self) return;
        QMetaObject::invokeMethod(self, [self, ok, bundle]() {
            if (!self || !ok) return;
            self->m_tapLens = bundle;
            self->m_tapLensActive = true;
            emit self->tapLensChanged();
            self->update();
        }, Qt::QueuedConnection);
    }).detach();
}

void TapScopeItem::setVocabPath(const QString &path) {
    if (m_vocabPath == path) return;
    m_vocabPath = path;
    emit vocabChanged();
    if (path.isEmpty() || !QFileInfo::exists(path)) return;
    if (m_vocabLoading->exchange(true)) return;
    QPointer<TapScopeItem> self(this);
    auto loadFlag = m_vocabLoading;
    std::thread([self, loadFlag, path]() {
        auto v = std::make_shared<TekkenVocab>();
        const bool ok = v->loadTekkenJson(path);
        loadFlag->store(false);
        if (!self) return;
        QMetaObject::invokeMethod(self, [self, ok, v]() {
            if (!self || !ok) return;
            self->m_vocab = v;
            self->m_thinkStartId = v->thinkStartId;
            self->m_thinkEndId = v->thinkEndId;
            emit self->vocabChanged();
        }, Qt::QueuedConnection);
    }).detach();
}

QString TapScopeItem::resolveTokenText(int tokenId) const {
    if (tokenId < 0) return {};
    if (m_vocab && tokenId < int(m_vocab->tokens.size())) {
        const QString &s = m_vocab->tokens[static_cast<std::size_t>(tokenId)];
        if (!s.isEmpty()) return sanitizeTapToken(s);
    }
    if (m_tapLens) {
        const QString s = m_tapLens->tokenForId(tokenId);
        if (!s.isEmpty()) return sanitizeTapToken(s);
    }
    return QString("#%1").arg(tokenId);
}

void TapScopeItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit accentColorChanged();
    update();
}

void TapScopeItem::clearTrace() {
    m_depthHistory.clear();
    m_depthPreds = {};
    m_lastTracePos = -1;
    m_traceResetPending = false;
    ++m_traceRevision;
    emit traceChanged();
    update();
}

void TapScopeItem::clearHistory() {
    m_samples.clear();
    m_depthHistory.clear();
    m_depthPreds = {};
    m_lastTracePos = -1;
    m_traceResetPending = false;
    ++m_traceRevision;
    m_prevFinal.clear();
    m_spectrum.fill(0.f);
    m_spectrumPeak.fill(0.f);
    m_packetsTotal = 0;
    m_phase = "IDLE";
    emit telemetryChanged();
    emit traceChanged();
    update();
}

void TapScopeItem::bindSocket() {
    if (m_socketPath.isEmpty()) return;
    const QByteArray p = m_socketPath.toUtf8();
    if (p.size() >= static_cast<int>(sizeof(sockaddr_un::sun_path))) return;

    ::unlink(p.constData());
    m_fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (m_fd < 0) return;

    int rcvbuf = 2 << 20;
    ::setsockopt(m_fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, p.constData(), static_cast<std::size_t>(p.size()) + 1);
    if (::bind(m_fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(m_fd);
        m_fd = -1;
        return;
    }

    m_boundPath = m_socketPath;
    m_boundDev = 0;
    m_boundIno = 0;
    struct stat st{};
    if (::lstat(p.constData(), &st) == 0) {
        m_boundDev = static_cast<std::uint64_t>(st.st_dev);
        m_boundIno = static_cast<std::uint64_t>(st.st_ino);
    }

    m_notifier = std::make_unique<QSocketNotifier>(m_fd, QSocketNotifier::Read, this);
    connect(m_notifier.get(), &QSocketNotifier::activated, this, &TapScopeItem::onSocketReadable);
}

void TapScopeItem::closeSocket() {
    m_notifier.reset();
    if (m_fd >= 0) {
        ::close(m_fd);
        m_fd = -1;
        if (!m_boundPath.isEmpty()) {
            const QByteArray p = m_boundPath.toUtf8();
            struct stat st{};
            if (::lstat(p.constData(), &st) == 0 &&
                static_cast<std::uint64_t>(st.st_dev) == m_boundDev &&
                static_cast<std::uint64_t>(st.st_ino) == m_boundIno) {
                ::unlink(p.constData());
            }
        }
        m_boundPath.clear();
        m_boundDev = 0;
        m_boundIno = 0;
    }
}

void TapScopeItem::onSocketReadable() {
    if (m_fd < 0) return;
    if (m_recvBuf.size() < 524288) m_recvBuf.resize(524288);
    m_inBurst = true;
    int burst = 0;
    while (burst++ < 32) {
        const ssize_t n = ::recv(m_fd, m_recvBuf.data(), m_recvBuf.size(), MSG_DONTWAIT);
        if (n < 4) break;
        std::uint32_t magic = 0;
        std::memcpy(&magic, m_recvBuf.data(), 4);
        if (magic == kTapMagic) {
            handleItap(m_recvBuf.data(), static_cast<std::size_t>(n));
        } else if (magic == kTokMagic) {
            handleItok(m_recvBuf.data(), static_cast<std::size_t>(n));
        }
    }
    m_inBurst = false;
    if (m_traceDirty) {
        m_traceDirty = false;
        emit traceChanged();
    }
    if (m_telemetryDirty) {
        m_telemetryDirty = false;
        emit telemetryChanged();
    }
}

void TapScopeItem::appendLiveToken(int tokenId, int pos, bool inThinking) {
    if (tokenId < 0) return;
    if (m_traceResetPending || (m_lastTracePos >= 0 && pos < m_lastTracePos)) {
        m_depthHistory.clear();
        m_traceResetPending = false;
    }
    m_lastTracePos = pos;

    DepthSnapshot ds;
    ds.pos = pos;
    ds.inThinking = inThinking;
    ds.entropyD3 = static_cast<float>(m_entropyD3);
    ds.preds[3].topId = tokenId;
    ds.preds[3].topProb = 1.0f;
    ds.preds[3].topTok = resolveTokenText(tokenId);
    if (m_tapLens) {
        auto it = m_tapLens->idToRow.find(tokenId);
        if (it != m_tapLens->idToRow.end()) {
            ds.targetPos = m_tapLens->projectUnitQ3(m_tapLens->WTop.data() + std::size_t(it->second) * m_tapLens->H);
        }
    }
    m_depthHistory.push_back(std::move(ds));
    while (m_depthHistory.size() > kMaxDepthHistory) m_depthHistory.pop_front();
    ++m_traceRevision;
    if (m_inBurst) {
        m_traceDirty = true;
    } else {
        emit traceChanged();
    }
}

void TapScopeItem::handleItok(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapTokenHeaderV1)) return;
    TapTokenHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    m_pos = hdr.pos;
    if (hdr.phase == 0) {
        m_traceResetPending = true;
        m_inThinking = false;
    }
    const std::size_t need = sizeof(TapTokenHeaderV1) + std::size_t(hdr.num_tokens) * sizeof(std::int32_t);
    if (len >= need && hdr.num_tokens > 0) {
        m_exactStream = true;
        const auto *ids = reinterpret_cast<const std::int32_t *>(data + sizeof(TapTokenHeaderV1));
        for (std::uint16_t i = 0; i < hdr.num_tokens; ++i) {
            if (ids[i] == m_thinkStartId) m_inThinking = true;
            else if (ids[i] == m_thinkEndId) m_inThinking = false;
            if (hdr.phase == 1) {
                const int tokPos = std::max(0, hdr.pos - int(hdr.num_tokens - 1 - i));
                appendLiveToken(ids[i], tokPos, m_inThinking);
            }
        }
    }
}

void TapScopeItem::decodeTapLensAsync(const std::uint16_t *raw, int H, int pos, int tokId, bool inThinking) {
    const auto lens = m_tapLens;
    if (!lens || H != lens->H) return;
    bool expected = false;
    if (!m_tapLensBusy->compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;

    std::vector<std::uint16_t> snap(raw, raw + std::size_t(4) * H);
    QPointer<TapScopeItem> self(this);
    auto busy = m_tapLensBusy;

    std::thread([self, lens, busy, snap = std::move(snap), H, pos, tokId, inThinking]() {
        std::array<std::vector<float>, 4> y4;
        std::array<std::array<float, 3>, 4> depthPos{};
        std::vector<float> hin(static_cast<std::size_t>(H));

        for (int d = 0; d < 4; ++d) {
            const std::uint16_t *src = snap.data() + std::size_t(d) * H;
            for (int c = 0; c < H; ++c) hin[static_cast<std::size_t>(c)] = bf16_to_f32(src[c]);

            y4[static_cast<std::size_t>(d)].resize(static_cast<std::size_t>(H));
            auto &yd = y4[static_cast<std::size_t>(d)];
            if (lens->hasR) {
                const float *Jd = lens->JR.data() + std::size_t(d) * H * H;
                for (int r = 0; r < H; ++r) {
                    const float *Jr = Jd + std::size_t(r) * H;
                    float acc = 0.f;
                    for (int c = 0; c < H; ++c) acc += Jr[c] * hin[static_cast<std::size_t>(c)];
                    yd[static_cast<std::size_t>(r)] = acc;
                }
                if (lens->hasRHub) {
                    projectOutUnit(yd, lens->rHub.data() + std::size_t(d) * H);
                }
            } else {
                yd = hin;
            }
            rmsNormalizeVec(yd, lens->finalRms);
            depthPos[static_cast<std::size_t>(d)] = lens->projectUnitQ3(yd.data());
        }

        const int V = lens->V_scan;
        std::array<std::vector<float>, 4> logits;
        std::array<float, 4> maxL = {-1e30f, -1e30f, -1e30f, -1e30f};
        std::array<float, 4> max2 = {-1e30f, -1e30f, -1e30f, -1e30f};
        std::array<int, 4> best1 = {0, 0, 0, 0};
        std::array<int, 4> best2 = {0, 0, 0, 0};
        for (int d = 0; d < 4; ++d) logits[static_cast<std::size_t>(d)].resize(static_cast<std::size_t>(V));

        const float *y0 = y4[0].data();
        const float *y1 = y4[1].data();
        const float *y2 = y4[2].data();
        const float *y3 = y4[3].data();
        for (int v = 0; v < V; ++v) {
            const float *w = lens->WTop.data() + std::size_t(v) * H;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int c = 0; c < H; ++c) {
                const float wc = w[c];
                s0 += wc * y0[c];
                s1 += wc * y1[c];
                s2 += wc * y2[c];
                s3 += wc * y3[c];
            }
            const float l[4] = {s0, s1, s2, s3};
            for (int d = 0; d < 4; ++d) {
                logits[static_cast<std::size_t>(d)][static_cast<std::size_t>(v)] = l[d];
                if (l[d] > maxL[d]) {
                    max2[d] = maxL[d];
                    best2[d] = best1[d];
                    maxL[d] = l[d];
                    best1[d] = v;
                } else if (l[d] > max2[d]) {
                    max2[d] = l[d];
                    best2[d] = v;
                }
            }
        }

        std::array<DepthPred, 4> preds{};
        std::array<double, 4> invSums{};
        for (int d = 0; d < 4; ++d) {
            double sumExp = 0.0;
            double sumPLogP = 0.0;
            const float ml = maxL[d];
            auto &lg = logits[static_cast<std::size_t>(d)];
            for (int v = 0; v < V; ++v) {
                const double e = std::exp(double(lg[static_cast<std::size_t>(v)] - ml));
                sumExp += e;
                lg[static_cast<std::size_t>(v)] = static_cast<float>(e);
            }
            const double invSum = 1.0 / std::max(sumExp, 1e-12);
            invSums[static_cast<std::size_t>(d)] = invSum;
            for (int v = 0; v < V; ++v) {
                const double p = double(lg[static_cast<std::size_t>(v)]) * invSum;
                if (p > 1e-9) sumPLogP += p * std::log(p);
            }
            DepthPred dp;
            dp.topId = lens->topIds[static_cast<std::size_t>(best1[d])];
            dp.topTok = sanitizeTapToken(lens->tokenAtRow(best1[d]));
            dp.topProb = static_cast<float>(double(lg[static_cast<std::size_t>(best1[d])]) * invSum);
            dp.altTok = sanitizeTapToken(lens->tokenAtRow(best2[d]));
            dp.altProb = static_cast<float>(double(lg[static_cast<std::size_t>(best2[d])]) * invSum);
            dp.entropy = static_cast<float>(-sumPLogP);
            preds[static_cast<std::size_t>(d)] = std::move(dp);
        }

        std::vector<int> candRows;
        auto addCand = [&](int rowIdx) {
            if (std::find(candRows.begin(), candRows.end(), rowIdx) == candRows.end())
                candRows.push_back(rowIdx);
        };
        for (int d = 3; d >= 0; --d) addCand(best1[d]);
        for (int d = 3; d >= 0; --d) addCand(best2[d]);

        std::vector<RaceCandidate> race;
        race.reserve(candRows.size());
        for (int rowIdx : candRows) {
            RaceCandidate rc;
            rc.id = lens->topIds[static_cast<std::size_t>(rowIdx)];
            rc.tok = sanitizeTapToken(lens->tokenAtRow(rowIdx));
            for (int d = 0; d < 4; ++d) {
                rc.probs[static_cast<std::size_t>(d)] =
                    static_cast<float>(double(logits[static_cast<std::size_t>(d)][static_cast<std::size_t>(rowIdx)]) *
                                       invSums[static_cast<std::size_t>(d)]);
            }
            race.push_back(std::move(rc));
        }
        std::sort(race.begin(), race.end(), [](const RaceCandidate &a, const RaceCandidate &b) {
            const float ma = std::max({a.probs[0], a.probs[1], a.probs[2], a.probs[3]});
            const float mb = std::max({b.probs[0], b.probs[1], b.probs[2], b.probs[3]});
            return ma > mb;
        });
        if (race.size() > 6) race.resize(6);

        int tgtRow = best1[3];
        if (tokId >= 0) {
            auto it = lens->idToRow.find(tokId);
            if (it != lens->idToRow.end()) tgtRow = it->second;
        }
        const auto targetPos = lens->projectUnitQ3(lens->WTop.data() + std::size_t(tgtRow) * H);

        const int tgtId = (tokId >= 0) ? tokId : preds[3].topId;
        int conv = 3;
        for (int d = 0; d < 4; ++d) {
            if (preds[static_cast<std::size_t>(d)].topId == tgtId) {
                conv = d;
                break;
            }
        }

        busy->store(false, std::memory_order_release);
        if (!self) return;
        QMetaObject::invokeMethod(
            self,
            [self, preds = std::move(preds), depthPos, targetPos, race = std::move(race), conv, pos, tokId, inThinking]() mutable {
                if (!self) return;
                self->m_depthPreds = preds;
                self->m_entropyD3 = preds[3].entropy;

                bool merged = false;
                for (int i = int(self->m_depthHistory.size()) - 1;
                     i >= std::max(0, int(self->m_depthHistory.size()) - 8); --i) {
                    auto &ds = self->m_depthHistory[static_cast<std::size_t>(i)];
                    if (ds.pos == pos && (tokId < 0 || ds.preds[3].topId == tokId)) {
                        const int exactId = ds.preds[3].topId;
                        const QString exactTok = ds.preds[3].topTok;
                        ds.preds = preds;
                        if (exactId >= 0) {
                            ds.preds[3].topId = exactId;
                            if (!exactTok.isEmpty()) ds.preds[3].topTok = exactTok;
                        }
                        ds.depthPos = depthPos;
                        ds.targetPos = targetPos;
                        ds.race = std::move(race);
                        ds.convergeDepth = conv;
                        ds.entropyD3 = preds[3].entropy;
                        ds.hasDepthPos = true;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    DepthSnapshot ds;
                    ds.preds = preds;
                    if (tokId >= 0) {
                        ds.preds[3].topId = tokId;
                        ds.preds[3].topTok = self->resolveTokenText(tokId);
                    }
                    ds.depthPos = depthPos;
                    ds.targetPos = targetPos;
                    ds.race = std::move(race);
                    ds.convergeDepth = conv;
                    ds.entropyD3 = preds[3].entropy;
                    ds.inThinking = inThinking;
                    ds.hasDepthPos = true;
                    ds.pos = pos;
                    self->m_depthHistory.push_back(std::move(ds));
                    while (self->m_depthHistory.size() > kMaxDepthHistory) self->m_depthHistory.pop_front();
                }
                ++self->m_traceRevision;
                emit self->traceChanged();
                emit self->telemetryChanged();
            },
            Qt::QueuedConnection);
    }).detach();
}

void TapScopeItem::handleItap(const std::uint8_t *data, std::size_t len) {
    if (len < sizeof(TapHeaderV1)) return;
    TapHeaderV1 hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));

    m_packetsTotal++;
    m_pos = hdr.pos;
    if (hdr.phase == 2) {
        m_phase = "IDLE";
        m_dirty = true;
        emit telemetryChanged();
        return;
    }
    m_phase = (hdr.phase == 0) ? "PREFILL" : "DECODE";
    m_specAccepted = hdr.spec_accepted;
    m_specWidth = hdr.spec_width;
    if (hdr.spec_width > 0) {
        m_specRatio = 0.85 * m_specRatio + 0.15 * static_cast<double>(hdr.spec_accepted + 1);
    }

    if (hdr.phase == 1 && m_lastDecodeUs > 0 && hdr.timestamp_us > m_lastDecodeUs) {
        const double dt = static_cast<double>(hdr.timestamp_us - m_lastDecodeUs) * 1e-6;
        const double stepToks = std::max(1.0, static_cast<double>(hdr.spec_accepted + 1));
        if (dt > 1e-4 && dt < 2.0) {
            const double inst = stepToks / dt;
            m_tokPerSec = (m_tokPerSec > 0.1) ? (0.8 * m_tokPerSec + 0.2 * inst) : inst;
        }
    }
    if (hdr.phase == 1) m_lastDecodeUs = hdr.timestamp_us;

    const int nTapsAll = std::min<int>(hdr.num_taps, 40);
    const int nTaps = std::min<int>(nTapsAll, 4);
    const int H = hdr.hidden_dim;
    const std::size_t need = sizeof(TapHeaderV1) + static_cast<std::size_t>(nTapsAll) * H * 2;
    if (nTapsAll <= 0 || H <= 0 || len < need) {
        emit telemetryChanged();
        return;
    }

    const auto *raw = reinterpret_cast<const std::uint16_t *>(data + sizeof(TapHeaderV1));
    Sample s;
    s.pos = hdr.pos;

    std::vector<float> tapsNxH(static_cast<std::size_t>(nTapsAll) * H, 0.f);
    std::vector<float> rmsAll(static_cast<std::size_t>(nTapsAll), 0.f);
    for (int d = 0; d < nTapsAll; ++d) {
        double ss = 0.0;
        const std::uint16_t *row = raw + static_cast<std::size_t>(d) * H;
        float *dst = tapsNxH.data() + static_cast<std::size_t>(d) * H;
        for (int i = 0; i < H; ++i) {
            const float rawV = bf16_to_f32(row[i]);
            const float v = std::isfinite(rawV) ? rawV : 0.f;
            dst[i] = v;
            ss += static_cast<double>(v) * v;
        }
        rmsAll[static_cast<std::size_t>(d)] = static_cast<float>(std::sqrt(ss / static_cast<double>(H)));
    }
    // Map arbitrary multi-layer streams cleanly onto the 4 quartile oscilloscope rows (exact [1,3,5,7] for 8-tap!)
    auto quartileIdx = [&](int q) -> int {
        if (nTapsAll <= 4) return std::clamp(q, 0, nTapsAll - 1);
        if ((nTapsAll % 4) == 0) return std::clamp(((q + 1) * nTapsAll) / 4 - 1, 0, nTapsAll - 1);
        return std::clamp(int(std::round(double(q) * double(nTapsAll - 1) / 3.0)), 0, nTapsAll - 1);
    };
    for (int q = 0; q < nTaps; ++q) {
        s.rms[static_cast<std::size_t>(q)] = rmsAll[static_cast<std::size_t>(quartileIdx(q))];
    }
    const float *curD0 = tapsNxH.data() + static_cast<std::size_t>(quartileIdx(0)) * H;
    const float *curD3 = tapsNxH.data() + static_cast<std::size_t>(nTapsAll - 1) * H;

    double dot03 = 0.0, n0 = 0.0, n3 = 0.0;
    for (int i = 0; i < H; ++i) {
        dot03 += static_cast<double>(curD0[i]) * curD3[i];
        n0 += static_cast<double>(curD0[i]) * curD0[i];
        n3 += static_cast<double>(curD3[i]) * curD3[i];
    }
    const double cos03 = dot03 / std::sqrt(std::max(n0 * n3, 1e-12));
    s.drift = static_cast<float>(std::clamp(1.0 - cos03, 0.0, 2.0));
    m_depthDrift = s.drift;

    if (static_cast<int>(m_prevFinal.size()) == H) {
        double dv = 0.0;
        for (int i = 0; i < H; ++i) {
            const double df = static_cast<double>(curD3[i]) - m_prevFinal[static_cast<std::size_t>(i)];
            dv += df * df;
        }
        s.vel = static_cast<float>(std::sqrt(dv / std::max(n3, 1e-12)));
    }
    m_latentVelocity = s.vel;
    m_prevFinal.assign(curD3, curD3 + H);

    const int binSz = std::max(1, H / 64);
    float maxBin = 1e-6f;
    for (int b = 0; b < 64; ++b) {
        double acc = 0.0;
        const int i0 = b * binSz;
        const int i1 = std::min(H, i0 + binSz);
        for (int i = i0; i < i1; ++i) acc += static_cast<double>(curD3[i]) * curD3[i];
        const float val = static_cast<float>(std::sqrt(acc / std::max(1, i1 - i0)));
        m_spectrum[static_cast<std::size_t>(b)] = val;
        maxBin = std::max(maxBin, val);
    }
    for (int b = 0; b < 64; ++b) {
        m_spectrum[static_cast<std::size_t>(b)] /= maxBin;
        m_spectrumPeak[static_cast<std::size_t>(b)] =
            std::max(m_spectrumPeak[static_cast<std::size_t>(b)], m_spectrum[static_cast<std::size_t>(b)]);
    }

    if (static_cast<int>(m_trigCos.size()) != H) {
        m_trigCos.resize(static_cast<std::size_t>(H));
        m_trigSin.resize(static_cast<std::size_t>(H));
        m_trigCos3.resize(static_cast<std::size_t>(H));
        for (int i = 0; i < H; ++i) {
            const double th = (2.0 * 3.14159265358979323846 * i) / H;
            m_trigCos[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(th));
            m_trigSin[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(th));
            m_trigCos3[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(3.0 * th + 0.7));
        }
    }
    double px = 0.0, py = 0.0, pz = 0.0;
    for (int i = 0; i < H; ++i) {
        const double v = curD3[i];
        px += v * m_trigCos[static_cast<std::size_t>(i)];
        py += v * m_trigSin[static_cast<std::size_t>(i)];
        pz += v * m_trigCos3[static_cast<std::size_t>(i)];
    }
    const double pn = std::sqrt(px * px + py * py + pz * pz + 1e-12);
    const double rad = std::clamp(0.38 + 0.48 * std::tanh(s.drift * 1.4), 0.2, 0.92);
    s.x = static_cast<float>((px / pn) * rad);
    s.y = static_cast<float>((py / pn) * rad);
    s.z = static_cast<float>((pz / pn) * rad);

    m_samples.push_back(s);
    while (m_samples.size() > 160) m_samples.pop_front();

    if (hdr.token_id == m_thinkStartId) m_inThinking = true;
    else if (hdr.token_id == m_thinkEndId) m_inThinking = false;
    if ((hdr.reserved & 0x40000000u) != 0u) m_inThinking = true;

    const QString tokText = resolveTokenText(hdr.token_id);

    if (hdr.phase == 0) {
        m_traceResetPending = true;
    } else if (hdr.phase == 1) {
        if (!m_exactStream && hdr.token_id >= 0) {
            appendLiveToken(hdr.token_id, hdr.pos, m_inThinking);
        }
        if (m_tapLens && nTaps >= 4 && H == m_tapLens->H) {
            if (nTapsAll == 4) {
                decodeTapLensAsync(raw, H, hdr.pos, hdr.token_id, m_inThinking);
            } else {
                std::vector<std::uint16_t> raw4(static_cast<std::size_t>(4) * H);
                for (int q = 0; q < 4; ++q) {
                    const int srcIdx = quartileIdx(q);
                    std::memcpy(raw4.data() + static_cast<std::size_t>(q) * H,
                                raw + static_cast<std::size_t>(srcIdx) * H,
                                static_cast<std::size_t>(H) * sizeof(std::uint16_t));
                }
                decodeTapLensAsync(raw4.data(), H, hdr.pos, hdr.token_id, m_inThinking);
            }
        }
    }

    // Forward full multi-depth FP32 residual packet live to Xenobrane Cortical Brane Stack!
    if (nTapsAll >= 1) {
        emit xenobraneTapReady(tapsNxH, nTapsAll, H, hdr.token_id, tokText, hdr.pos, m_inThinking, hdr.phase == 0);
    }

    m_dirty = true;
    if (m_inBurst) {
        m_telemetryDirty = true;
    } else {
        emit telemetryChanged();
    }
}

void TapScopeItem::mousePressEvent(QMouseEvent *event) {
    m_dragging = true;
    m_lastMouse = event->position();
}

void TapScopeItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging) return;
    const QPointF d = event->position() - m_lastMouse;
    m_lastMouse = event->position();
    m_yaw += d.x() * 0.012;
    m_pitch = std::clamp(m_pitch + d.y() * 0.012, -1.35, 1.35);
    update();
}

void TapScopeItem::mouseReleaseEvent(QMouseEvent *) {
    m_dragging = false;
}

void TapScopeItem::wheelEvent(QWheelEvent *event) {
    const double step = event->angleDelta().y() > 0 ? 1.1 : 0.91;
    m_zoom = std::clamp(m_zoom * step, 0.55, 2.2);
    update();
}

void TapScopeItem::paint(QPainter *p) {
    const double W = width();
    const double H = height();
    if (W < 40 || H < 40) return;

    p->setRenderHint(QPainter::Antialiasing, true);
    p->fillRect(QRectF(0, 0, W, H), QColor("#10080a"));

    const double x1 = W * 0.44;
    const double x2 = W * 0.72;
    p->setPen(QPen(QColor("#341a21"), 1));
    p->drawLine(QPointF(x1, 8), QPointF(x1, H - 8));
    p->drawLine(QPointF(x2, 8), QPointF(x2, H - 8));

    QFont mono("monospace");
    mono.setPixelSize(9);
    p->setFont(mono);

    // ── Pane 1: 4-Depth Wide-Residual RMS Oscilloscope (L9 / L19 / L29 / L39) ───────────────────
    const QRectF rScope(10, 22, x1 - 20, H - 32);
    p->setPen(QColor("#a3828a"));
    p->drawText(QRectF(10, 4, x1 - 140, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("4-DEPTH SCOPE · %1 · DRIFT %2").arg(m_phase).arg(m_depthDrift, 0, 'f', 2));

    p->setPen(QPen(QColor("#221116"), 1));
    for (int g = 0; g <= 4; ++g) {
        const double gy = rScope.top() + (rScope.height() * g) / 4.0;
        p->drawLine(QPointF(rScope.left(), gy), QPointF(rScope.right(), gy));
    }

    const std::array<QColor, 4> dCols = {QColor("#e4b267"), QColor("#f08ca0"), QColor("#e67e45"),
                                         m_accent};
    const std::array<QString, 4> dLbls = {"D0", "D1", "D2", "D3"};

    if (!m_samples.empty()) {
        float maxRms = 1.0f;
        for (const auto &s : m_samples) {
            for (float r : s.rms) maxRms = std::max(maxRms, r);
        }
        const int N = static_cast<int>(m_samples.size());
        for (int d = 0; d < 4; ++d) {
            QPainterPath path;
            for (int i = 0; i < N; ++i) {
                const double px = rScope.left() + (rScope.width() * i) / std::max(1, N - 1);
                const double norm = std::clamp(m_samples[static_cast<std::size_t>(i)].rms[static_cast<std::size_t>(d)] / maxRms, 0.0f, 1.0f);
                const double py = rScope.bottom() - norm * (rScope.height() - 6) - 3;
                if (i == 0) path.moveTo(px, py);
                else path.lineTo(px, py);
            }
            QColor glow = dCols[static_cast<std::size_t>(d)];
            glow.setAlpha(48);
            p->setPen(QPen(glow, 4.0));
            p->drawPath(path);
            p->setPen(QPen(dCols[static_cast<std::size_t>(d)], 1.6));
            p->drawPath(path);
        }
    } else {
        p->setPen(QColor("#6e4e56"));
        p->drawText(rScope, Qt::AlignCenter, "Waiting for live ITAP stream… (send a prompt)");
    }

    for (int d = 0; d < 4; ++d) {
        const double lx = rScope.right() - (4 - d) * 26;
        p->setPen(dCols[static_cast<std::size_t>(d)]);
        p->drawText(QPointF(lx, 14), dLbls[static_cast<std::size_t>(d)]);
    }

    // ── Pane 2: 64-Bin Residual Energy Spectrum ──────────────────────────────────────────────────
    const QRectF rSpec(x1 + 10, 22, x2 - x1 - 20, H - 32);
    p->setPen(QColor("#a3828a"));
    p->drawText(QRectF(x1 + 10, 4, x2 - x1 - 18, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("64-BIN SPECTRUM · MTP %1x").arg(m_specRatio, 0, 'f', 2));

    const double barW = std::max(1.5, rSpec.width() / 64.0);
    for (int b = 0; b < 64; ++b) {
        const double v = std::clamp(static_cast<double>(m_spectrum[static_cast<std::size_t>(b)]), 0.0, 1.0);
        const double pk = std::clamp(static_cast<double>(m_spectrumPeak[static_cast<std::size_t>(b)]), 0.0, 1.0);
        const double bx = rSpec.left() + b * barW;
        const double bh = v * (rSpec.height() - 4);
        // Velvety Bordeaux -> Crimson -> Rose -> Champagne Gold ramp
        QColor bc = QColor::fromHsvF(std::fmod(0.93 + 0.18 * (b / 64.0), 1.0), 0.72, 0.86);
        p->fillRect(QRectF(bx, rSpec.bottom() - bh, std::max(1.0, barW - 1.0), bh), bc);
        const double py = rSpec.bottom() - pk * (rSpec.height() - 4);
        p->fillRect(QRectF(bx, py - 1.5, std::max(1.0, barW - 1.0), 1.5), QColor("#f2c57c"));
    }

    // ── Pane 3: Interactive 3D Latent Sphere ─────────────────────────────────────────────────────
    const QRectF rSph(x2 + 8, 22, W - x2 - 16, H - 30);
    p->setPen(QColor("#a3828a"));
    p->drawText(QRectF(x2 + 10, 4, W - x2 - 16, 14), Qt::AlignLeft | Qt::AlignVCenter,
                QString("3D SPHERE · POS %1").arg(m_pos));

    const double cx = rSph.center().x();
    const double cy = rSph.center().y();
    const double rad = std::min(rSph.width(), rSph.height()) * 0.42 * m_zoom;

    p->setPen(QPen(QColor("#2f171e"), 1));
    p->drawEllipse(QPointF(cx, cy), rad, rad);
    for (int ring = 0; ring < 3; ++ring) {
        QPainterPath rp;
        bool first = true;
        for (int a = 0; a <= 48; ++a) {
            const double th = (2.0 * 3.14159265358979323846 * a) / 48.0;
            Vec3 v;
            if (ring == 0) v = {std::cos(th), 0.0, std::sin(th)};
            else if (ring == 1) v = {std::cos(th), std::sin(th), 0.0};
            else v = {0.0, std::sin(th), std::cos(th)};
            QPointF pt;
            double depth = 0.0;
            if (project3(cx, cy, rad, rotate3(v, m_yaw, m_pitch), pt, depth)) {
                if (first) { rp.moveTo(pt); first = false; }
                else rp.lineTo(pt);
            }
        }
        p->drawPath(rp);
    }

    const int nS = static_cast<int>(m_samples.size());
    if (nS > 1) {
        const int start = std::max(0, nS - 80);
        QPointF prevPt;
        bool hasPrev = false;
        for (int i = start; i < nS; ++i) {
            const auto &sm = m_samples[static_cast<std::size_t>(i)];
            QPointF pt;
            double depth = 0.0;
            if (project3(cx, cy, rad, rotate3({sm.x, sm.y, sm.z}, m_yaw, m_pitch), pt, depth)) {
                const double t = static_cast<double>(i - start) / std::max(1, nS - 1 - start);
                QColor col = m_accent;
                col.setAlphaF(0.15 + 0.85 * t);
                if (hasPrev) {
                    p->setPen(QPen(col, 1.0 + 1.4 * t));
                    p->drawLine(prevPt, pt);
                }
                prevPt = pt;
                hasPrev = true;
            }
        }
        if (hasPrev) {
            p->setPen(Qt::NoPen);
            p->setBrush(QColor("#ffffff"));
            p->drawEllipse(prevPt, 3.0, 3.0);
        }
    }
}
