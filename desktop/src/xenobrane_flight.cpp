#include "xenobrane_flight.h"
#include "tap_scope.h"

#include <QFile>
#include <QFileInfo>
#include <QFontMetrics>
#include <QHoverEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMouseEvent>
#include <QPainter>
#include <QRadialGradient>
#include <QVariantMap>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kLatScale = 0.46f * kPi;
constexpr float kSX = 1.68f;
constexpr float kSZ = 0.94f;
constexpr float kHScale = 0.88f;
constexpr float kYBase = -0.34f;

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float smoothstepf(float e0, float e1, float x) {
    const float t = clampf((x - e0) / std::max(1e-5f, e1 - e0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

inline float catmullRom(float p0, float p1, float p2, float p3, float t) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    return 0.5f * ((2.f * p1) + (-p0 + p2) * t +
                   (2.f * p0 - 5.f * p1 + 4.f * p2 - p3) * t2 +
                   (-p0 + 3.f * p1 - 3.f * p2 + p3) * t3);
}

void upsampleBicubic(const std::vector<float> &src, int sLon, int sLat,
                     std::vector<float> &dst, int dLon, int dLat) {
    std::vector<float> tmp(static_cast<std::size_t>(dLon * sLat), 0.f);
    const float sx = float(sLon - 1) / float(dLon - 1);
    const float sy = float(sLat - 1) / float(dLat - 1);
    for (int j = 0; j < sLat; ++j) {
        const int row = j * sLon;
        const int outRow = j * dLon;
        for (int i = 0; i < dLon; ++i) {
            const float fx = i * sx;
            const int x1 = std::min(sLon - 2, int(fx));
            const float t = fx - float(x1);
            const int x0 = std::max(0, x1 - 1);
            const int x2 = std::min(sLon - 1, x1 + 1);
            const int x3 = std::min(sLon - 1, x1 + 2);
            tmp[outRow + i] = catmullRom(src[row + x0], src[row + x1], src[row + x2], src[row + x3], t);
        }
    }
    dst.resize(static_cast<std::size_t>(dLon * dLat));
    for (int j = 0; j < dLat; ++j) {
        const float fy = j * sy;
        const int y1 = std::min(sLat - 2, int(fy));
        const float t = fy - float(y1);
        const int y0 = std::max(0, y1 - 1);
        const int y2 = std::min(sLat - 1, y1 + 1);
        const int y3 = std::min(sLat - 1, y1 + 2);
        const int r0 = y0 * dLon, r1 = y1 * dLon, r2 = y2 * dLon, r3 = y3 * dLon;
        const int ro = j * dLon;
        for (int i = 0; i < dLon; ++i) {
            dst[ro + i] = std::max(0.f, catmullRom(tmp[r0 + i], tmp[r1 + i], tmp[r2 + i], tmp[r3 + i], t));
        }
    }
}

inline void unitToLonLat(float ux, float uy, float uz, float &lonN, float &latN) {
    lonN = std::atan2(uy, ux) / kPi;
    latN = clampf(std::asin(clampf(uz, -1.f, 1.f)) / kLatScale, -1.f, 1.f);
}

// Luxurious Parisian Bordeaux fMRI palette (Deep Oxblood -> Merlot -> Carmine Ruby -> Vermilion -> Champagne Gold)
inline void fmriColor(float z, float &r, float &g, float &b) {
    const float t = clampf(z, 0.f, 1.f);
    if (t < 0.24f) {
        const float u = t / 0.24f;
        r = 0.11f + (0.36f - 0.11f) * u;
        g = 0.03f + (0.06f - 0.03f) * u;
        b = 0.05f + (0.12f - 0.05f) * u;
    } else if (t < 0.52f) {
        const float u = (t - 0.24f) / 0.28f;
        r = 0.36f + (0.76f - 0.36f) * u;
        g = 0.06f + (0.14f - 0.06f) * u;
        b = 0.12f + (0.24f - 0.12f) * u;
    } else if (t < 0.78f) {
        const float u = (t - 0.52f) / 0.26f;
        r = 0.76f + (0.95f - 0.76f) * u;
        g = 0.14f + (0.56f - 0.14f) * u;
        b = 0.24f + (0.22f - 0.24f) * u;
    } else {
        const float u = (t - 0.78f) / 0.22f;
        r = 0.95f + (1.00f - 0.95f) * u;
        g = 0.56f + (0.90f - 0.56f) * u;
        b = 0.22f + (0.64f - 0.22f) * u;
    }
}

inline void shadeVertex(float hAct, float nx, float ny, float nz, float &outR, float &outG, float &outB) {
    if (nz < 0.f) {
        nx = -nx; ny = -ny; nz = -nz;
    }
    const float invN = 1.f / std::max(1e-6f, std::sqrt(nx * nx + ny * ny + nz * nz));
    nx *= invN; ny *= invN; nz *= invN;

    // Warm salon key light + subtle ruby-amber rim highlight
    const float d1 = std::max(0.f, nx * -0.4259f + ny * 0.7382f + nz * 0.5205f);
    const float d2 = std::max(0.f, nx * 0.7574f + ny * -0.2705f + nz * -0.5951f);
    const float nh = std::max(0.f, nx * -0.2512f + ny * 0.4354f + nz * 0.8652f);
    const float spec = std::pow(nh, 20.f) * 0.24f;

    float br, bg, bb;
    fmriColor(hAct, br, bg, bb);
    const float glow = smoothstepf(0.55f, 1.0f, hAct) * 0.40f;
    const float lit = 0.32f + 0.74f * d1 + glow;
    outR = clampf(br * lit + 0.18f * d2 + spec * 1.05f, 0.f, 1.f);
    outG = clampf(bg * lit + 0.08f * d2 + spec * 0.90f, 0.f, 1.f);
    outB = clampf(bb * lit + 0.06f * d2 + spec * 0.76f, 0.f, 1.f);
}

inline void blendPixel(std::uint32_t *dst, int r, int g, int b, int a) {
    if (a <= 0) return;
    if (a >= 254) {
        *dst = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
        return;
    }
    const std::uint32_t bg = *dst;
    const int br = int((bg >> 16) & 0xFFu);
    const int bgc = int((bg >> 8) & 0xFFu);
    const int bb = int(bg & 0xFFu);
    const int inv = 255 - a;
    const int nr = (r * a + br * inv) >> 8;
    const int ng = (g * a + bgc * inv) >> 8;
    const int nb = (b * a + bb * inv) >> 8;
    *dst = 0xFF000000u | (std::uint32_t(nr) << 16) | (std::uint32_t(ng) << 8) | std::uint32_t(nb);
}

QString cleanTokChip(const QString &s) {
    QString out = s;
    out.replace('\n', QString::fromUtf8("↵"));
    out.replace('\r', "");
    out.replace('\t', QString::fromUtf8("⇥"));
    if (out.trimmed().isEmpty()) return QString::fromUtf8("␣");
    return out;
}

}  // namespace

XenobraneFlightItem::XenobraneFlightItem(QQuickItem *parent)
    : QQuickPaintedItem(parent) {
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
    setAcceptHoverEvents(true);
    setRenderTarget(QQuickPaintedItem::Image);
    setAntialiasing(true);

    initUnitGrids();
    m_curZCan.assign(kNGrid, 0.f);
    m_curZAct.assign(kNGrid, 0.f);

    m_timer.setInterval(16);  // ~60 FPS smooth morph, orbit, beacon pulse, and live flight!
    connect(&m_timer, &QTimer::timeout, this, &XenobraneFlightItem::tickAnimation);
    m_timer.start();
}

XenobraneFlightItem::~XenobraneFlightItem() = default;

void XenobraneFlightItem::initUnitGrids() {
    auto build = [](int nLon, int nLat, std::vector<float> &V) {
        V.resize(static_cast<std::size_t>(nLon * nLat * 3));
        for (int j = 0; j < nLat; ++j) {
            const float lat = (-0.46f + (0.92f * float(j)) / float(nLat - 1)) * kPi;
            const float cl = std::cos(lat), sl = std::sin(lat);
            for (int i = 0; i < nLon; ++i) {
                const float lon = (-1.f + (2.f * float(i)) / float(nLon - 1)) * kPi;
                const int g = (j * nLon + i) * 3;
                V[g] = cl * std::cos(lon);
                V[g + 1] = cl * std::sin(lon);
                V[g + 2] = sl;
            }
        }
    };
    build(kLowLon, kLowLat, m_vGridLow);
    build(kNLon, kNLat, m_vGridFull);
}

void XenobraneFlightItem::setSource(TapScopeItem *src) {
    if (m_source == src) return;
    if (m_source) disconnect(m_source, nullptr, this, nullptr);
    m_source = src;
    if (m_source) {
        connect(m_source, &TapScopeItem::xenobraneTapReady, this,
                [this](const std::vector<float> &taps, int hDim, int tokId, const QString &tokText,
                       int pos, bool inThinking, bool isPrefill) {
                    ingestLiveTap(taps, hDim, tokId, tokText, pos, inThinking, isPrefill);
                });
    }
    emit sourceChanged();
}

void XenobraneFlightItem::setPackPath(const QString &path) {
    if (m_packPath == path) return;
    m_packPath = path;
    emit packPathChanged();
    loadPackFile();
}

void XenobraneFlightItem::setAccentColor(const QColor &c) {
    if (m_accent == c) return;
    m_accent = c;
    emit accentColorChanged();
    update();
}

bool XenobraneFlightItem::isLiveFit() const {
    return m_pack && m_pack->isLiveFit;
}

QString XenobraneFlightItem::famTag() const {
    return m_pack ? m_pack->famTag : QString("6-Family Frontier Xenobrane");
}

QString XenobraneFlightItem::modeText() const {
    return m_pack ? m_pack->modeText : QString("Unloaded");
}

QString XenobraneFlightItem::probeCosSummary() const {
    if (!m_pack) return "";
    return QString("D0:%1 · D1:%2 · D2:%3 · D3:%4")
        .arg(m_pack->probeCos[0], 0, 'f', 2)
        .arg(m_pack->probeCos[1], 0, 'f', 2)
        .arg(m_pack->probeCos[2], 0, 'f', 2)
        .arg(m_pack->probeCos[3], 0, 'f', 2);
}

void XenobraneFlightItem::reloadPack() { loadPackFile(); }

void XenobraneFlightItem::loadPackFile() {
    if (m_packPath.isEmpty() || !QFileInfo::exists(m_packPath)) {
        m_pack.reset();
        m_statusText = "No Xenobrane pack found — click FIT PLATO'S KEY or run tools/fit_xenobrane.py";
        emit packChanged();
        update();
        return;
    }

    QFile f(m_packPath);
    if (!f.open(QIODevice::ReadOnly)) {
        m_statusText = "Failed to open Xenobrane pack: " + m_packPath;
        emit packChanged();
        return;
    }
    const QByteArray raw = f.readAll();
    if (raw.size() < 32) {
        m_statusText = "Invalid Xenobrane pack (too small)";
        emit packChanged();
        return;
    }

    const auto *p = reinterpret_cast<const std::uint8_t *>(raw.constData());
    const auto *end = p + raw.size();
    if (std::memcmp(p, "XBRN", 4) != 0) {
        m_statusText = "Invalid Xenobrane magic (expected XBRN)";
        emit packChanged();
        return;
    }

    auto readU32 = [&](std::uint32_t &v) -> bool {
        if (p + 4 > end) return false;
        std::memcpy(&v, p, 4);
        p += 4;
        return true;
    };
    p += 4;
    std::uint32_t ver = 0, nConcepts = 0, kDim = 0, nTaps = 0, hDim = 0, flags = 0, metaBytes = 0;
    if (!readU32(ver) || !readU32(nConcepts) || !readU32(kDim) || !readU32(nTaps) ||
        !readU32(hDim) || !readU32(flags) || !readU32(metaBytes) || ver != 1 ||
        nConcepts == 0 || kDim != 64 || nTaps != 4) {
        m_statusText = "Unsupported XBRN header version or dimensions";
        emit packChanged();
        return;
    }

    auto pk = std::make_shared<XenoPack>();
    pk->numConcepts = int(nConcepts);
    pk->kDim = int(kDim);
    pk->numTaps = int(nTaps);
    pk->hiddenDim = int(hDim);
    pk->isLiveFit = (flags & 1u) != 0u;

    auto readBytes = [&](void *dst, std::size_t nBytes) -> bool {
        if (p + nBytes > end) return false;
        std::memcpy(dst, p, nBytes);
        p += nBytes;
        return true;
    };

    const std::size_t C = nConcepts;
    const std::size_t K = kDim;
    const std::size_t H = hDim;
    pk->lon.resize(C);
    pk->lat.resize(C);
    pk->canopyH.resize(C);
    pk->uXeno.resize(C * K);
    pk->muX.resize(4 * H);
    pk->wPk.resize(4 * H * K);
    pk->muT.resize(4 * K);

    if (!readBytes(pk->tapBlocks.data(), 4 * sizeof(int)) ||
        !readBytes(pk->probeCos.data(), 4 * sizeof(float)) ||
        !readBytes(pk->lon.data(), C * sizeof(float)) ||
        !readBytes(pk->lat.data(), C * sizeof(float)) ||
        !readBytes(pk->canopyH.data(), C * sizeof(float)) ||
        !readBytes(pk->uXeno.data(), C * K * sizeof(float)) ||
        !readBytes(pk->muX.data(), 4 * H * sizeof(float)) ||
        !readBytes(pk->wPk.data(), 4 * H * K * sizeof(float)) ||
        !readBytes(pk->muT.data(), 4 * K * sizeof(float)) ||
        p + metaBytes > end) {
        m_statusText = "Truncated XBRN pack";
        emit packChanged();
        return;
    }

    const QJsonObject meta =
        QJsonDocument::fromJson(QByteArray(reinterpret_cast<const char *>(p), int(metaBytes))).object();
    pk->famTag = meta.value("fam_tag").toString("6-Family Frontier Xenobrane");
    pk->modeText = meta.value("mode").toString(pk->isLiveFit ? "Live Plato's Key" : "Bootstrap");
    const QJsonArray carr = meta.value("concepts").toArray();
    pk->concepts.resize(C);
    for (std::size_t i = 0; i < C; ++i) {
        const auto obj = (int(i) < carr.size()) ? carr[int(i)].toObject() : QJsonObject{};
        pk->concepts[i].name = obj.value("n").toString(QString("Concept %1").arg(i));
        pk->concepts[i].fullName = obj.value("fn").toString(pk->concepts[i].name);
        pk->concepts[i].domain = obj.value("d").toString("General");
        pk->concepts[i].isXeno = obj.value("x").toInt(0) != 0;
    }

    // Build 3D unit-sphere coordinates + 36x18 spatial hash buckets
    pk->cU3.resize(C * 3);
    pk->bins.assign(kBLon * kBLat, {});
    for (std::size_t i = 0; i < C; ++i) {
        const float lon = pk->lon[i] * kPi;
        const float lat = pk->lat[i] * kLatScale;
        const float cl = std::cos(lat);
        pk->cU3[i * 3 + 0] = cl * std::cos(lon);
        pk->cU3[i * 3 + 1] = cl * std::sin(lon);
        pk->cU3[i * 3 + 2] = std::sin(lat);

        const int bi = std::clamp(int((pk->lon[i] + 1.f) * 0.5f * kBLon), 0, kBLon - 1);
        const int bj = std::clamp(int((pk->lat[i] + 1.f) * 0.5f * kBLat), 0, kBLat - 1);
        pk->bins[bj * kBLon + bi].push_back(int(i));
    }

    m_pack = pk;
    m_curRes.assign(C, 0.f);
    m_rawSims.assign(C, 0.f);
    m_statusText = QString("%1 · %2 concepts · %3")
                       .arg(QFileInfo(m_packPath).fileName())
                       .arg(C)
                       .arg(pk->isLiveFit ? "LIVE CORTICAL FIT" : "BOOTSTRAP");
    m_canopyDirty = true;
    m_terrainDirty = true;
    rebuildCanopyGrid();
    syncFrame(true);
    emit packChanged();
    update();
}

void XenobraneFlightItem::evalFieldOnGrid(const std::vector<float> &vGrid, int nLon, int nLat,
                                          const std::vector<float> &weights, float kappa,
                                          std::vector<float> &outArr) const {
    if (!m_pack) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    const float cosCut = std::max(-1.f, 1.f - 10.f / kappa);
    const float thetaCut = std::acos(cosCut);
    const int dLatBins = std::min(kBLat, int(std::ceil(thetaCut / (0.92f * kPi / float(kBLat)))) + 1);
    const bool useBuckets = thetaCut < 0.72f;

    outArr.resize(static_cast<std::size_t>(nLon * nLat));
    std::vector<int> candBuf(static_cast<std::size_t>(C));
    std::vector<float> dotBuf(static_cast<std::size_t>(C));

    for (int j = 0; j < nLat; ++j) {
        const float latNorm = -1.f + (2.f * float(j)) / float(nLat - 1);
        const float cosLat = std::max(0.14f, std::cos(latNorm * kLatScale));
        const int bj0 = std::clamp(int((latNorm + 1.f) * 0.5f * kBLat), 0, kBLat - 1);
        const int dLonBins = std::min(kBLon >> 1, int(std::ceil(thetaCut / ((2.f * kPi / float(kBLon)) * cosLat))) + 1);
        const int jMin = std::max(0, bj0 - dLatBins);
        const int jMax = std::min(kBLat - 1, bj0 + dLatBins);

        for (int i = 0; i < nLon; ++i) {
            const int g = j * nLon + i;
            const float gx = vGrid[g * 3 + 0];
            const float gy = vGrid[g * 3 + 1];
            const float gz = vGrid[g * 3 + 2];

            float dm = -2.f;
            int nCand = 0;
            if (useBuckets) {
                const float lonNorm = -1.f + (2.f * float(i)) / float(nLon - 1);
                const int bi0 = std::clamp(int((lonNorm + 1.f) * 0.5f * kBLon), 0, kBLon - 1);
                for (int bj = jMin; bj <= jMax; ++bj) {
                    const int rowOff = bj * kBLon;
                    for (int db = -dLonBins; db <= dLonBins; ++db) {
                        const int bi = (bi0 + db + kBLon) % kBLon;
                        for (int p : pk.bins[rowOff + bi]) {
                            const float d = gx * pk.cU3[p * 3] + gy * pk.cU3[p * 3 + 1] + gz * pk.cU3[p * 3 + 2];
                            if (d > dm) dm = d;
                            candBuf[nCand] = p;
                            dotBuf[nCand] = d;
                            ++nCand;
                        }
                    }
                }
            }
            if (!useBuckets || nCand == 0) {
                dm = -2.f;
                nCand = C;
                for (int p = 0; p < C; ++p) {
                    const float d = gx * pk.cU3[p * 3] + gy * pk.cU3[p * 3 + 1] + gz * pk.cU3[p * 3 + 2];
                    if (d > dm) dm = d;
                    candBuf[p] = p;
                    dotBuf[p] = d;
                }
            }

            const float dCut = dm - 10.f / kappa;
            float sw = 0.f, sV = 0.f;
            for (int k = 0; k < nCand; ++k) {
                const float d = dotBuf[k];
                if (d >= dCut) {
                    const float w = std::exp(kappa * (d - dm));
                    sw += w;
                    sV += w * weights[static_cast<std::size_t>(candBuf[k])];
                }
            }
            outArr[g] = sV / (sw + 1e-12f);
        }
    }
}

void XenobraneFlightItem::evalAdaptiveField(const std::vector<float> &weights, float deg,
                                            std::vector<float> &outFull) const {
    const float rad = deg * kPi / 180.f;
    const float kappa = 1.f / std::max(1e-5f, rad * rad);
    if (deg >= 6.0f) {
        std::vector<float> low;
        evalFieldOnGrid(m_vGridLow, kLowLon, kLowLat, weights, kappa, low);
        upsampleBicubic(low, kLowLon, kLowLat, outFull, kNLon, kNLat);
    } else {
        evalFieldOnGrid(m_vGridFull, kNLon, kNLat, weights, kappa, outFull);
    }
}

void XenobraneFlightItem::rebuildCanopyGrid() {
    if (!m_pack) return;
    evalAdaptiveField(m_pack->canopyH, std::max(8.5f, float(m_fmriSharpness)), m_curZCan);
    float mx = 1e-6f;
    for (float v : m_curZCan) mx = std::max(mx, v);
    const float inv = 1.f / (mx + 1e-8f);
    for (float &v : m_curZCan) v *= inv;
    m_canopyDirty = false;
}

float XenobraneFlightItem::sampleGrid(const std::vector<float> &grid, float lonN, float latN) const {
    const float fx = clampf(((lonN + 1.f) * 0.5f) * float(kNLon - 1), 0.f, float(kNLon) - 1.0001f);
    const float fy = clampf(((latN + 1.f) * 0.5f) * float(kNLat - 1), 0.f, float(kNLat) - 1.0001f);
    const int x0 = int(fx), y0 = int(fy);
    const float tx = fx - float(x0), ty = fy - float(y0);
    const int i00 = y0 * kNLon + x0;
    return (1.f - ty) * ((1.f - tx) * grid[i00] + tx * grid[i00 + 1]) +
           ty * ((1.f - tx) * grid[i00 + kNLon] + tx * grid[i00 + kNLon + 1]);
}

void XenobraneFlightItem::computeAttractorFromZ(const float *z64, float out3[3]) const {
    if (!m_pack) {
        out3[0] = 1.f; out3[1] = 0.f; out3[2] = 0.f;
        return;
    }
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;
    int topIdx[12]{};
    float topVal[12];
    for (int m = 0; m < 12; ++m) topVal[m] = -9.f;

    for (int i = 0; i < C; ++i) {
        const float *u = pk.uXeno.data() + i * 64;
        float dot = 0.f;
        for (int k = 0; k < 64; ++k) dot += u[k] * z64[k];
        if (dot > topVal[11]) {
            int pos = 11;
            while (pos > 0 && dot > topVal[pos - 1]) {
                topVal[pos] = topVal[pos - 1];
                topIdx[pos] = topIdx[pos - 1];
                --pos;
            }
            topVal[pos] = dot;
            topIdx[pos] = i;
        }
    }

    float sx = 0.f, sy = 0.f, sz = 0.f;
    for (int m = 0; m < 12; ++m) {
        const float w = std::exp((topVal[m] - topVal[0]) * 9.f);
        const int id = topIdx[m];
        sx += w * pk.cU3[id * 3 + 0];
        sy += w * pk.cU3[id * 3 + 1];
        sz += w * pk.cU3[id * 3 + 2];
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sx * sx + sy * sy + sz * sz));
    out3[0] = sx * inv;
    out3[1] = sy * inv;
    out3[2] = sz * inv;
}

void XenobraneFlightItem::ingestLiveTap(const std::vector<float> &taps4xH, int hiddenDim,
                                        int tokenId, const QString &tokText, int pos,
                                        bool inThinking, bool isPrefill) {
    if (!m_pack || hiddenDim != m_pack->hiddenDim ||
        static_cast<int>(taps4xH.size()) < 4 * hiddenDim) {
        return;
    }

    // Start a fresh thought-flight automatically when a new generation resets sequence pos
    if (pos <= m_lastIngestedPos && m_steps.size() > 1) {
        m_steps.clear();
        m_playT = 0.0;
    }
    m_lastIngestedPos = pos;

    const auto &pk = *m_pack;
    const int H = pk.hiddenDim;
    const float beta = float(m_emaBeta);

    FlightStep step;
    step.tokenId = tokenId;
    step.tokText = tokText.isEmpty() ? QString("#%1").arg(tokenId) : tokText;
    step.pos = pos;
    step.inThinking = inThinking;
    step.isPrefill = isPrefill;

    // Project all 4 depth taps (D0..D3) through closed-form Plato's Key W_PK[d]:
    //   z_raw = unit( (unit(h) - mu_x[d]) @ W_pk[d] + mu_t[d] )
    std::vector<float> hUnit(static_cast<std::size_t>(H));
    for (int d = 0; d < 4; ++d) {
        const float *h = taps4xH.data() + d * H;
        double n2 = 0.0;
        for (int i = 0; i < H; ++i) n2 += double(h[i]) * double(h[i]);
        const float invN = 1.f / std::max(1e-8f, float(std::sqrt(n2)));
        const float *muX = pk.muX.data() + d * H;
        for (int i = 0; i < H; ++i) hUnit[i] = h[i] * invN - muX[i];

        const float *wPk = pk.wPk.data() + static_cast<std::size_t>(d) * H * 64;
        const float *muT = pk.muT.data() + d * 64;
        float z[64];
        for (int k = 0; k < 64; ++k) z[k] = muT[k];
        for (int i = 0; i < H; ++i) {
            const float x = hUnit[i];
            const float *wRow = wPk + static_cast<std::size_t>(i) * 64;
            for (int k = 0; k < 64; ++k) z[k] += x * wRow[k];
        }
        float zSq = 0.f;
        for (int k = 0; k < 64; ++k) zSq += z[k] * z[k];
        const float invZ = 1.f / std::max(1e-8f, std::sqrt(zSq));
        for (int k = 0; k < 64; ++k) step.rawZ[d][k] = z[k] * invZ;

        if (m_steps.empty() || beta < 0.01f) {
            step.emaZ[d] = step.rawZ[d];
        } else {
            const auto &prev = m_steps.back().emaZ[d];
            float eSq = 0.f;
            for (int k = 0; k < 64; ++k) {
                const float v = beta * prev[k] + (1.f - beta) * step.rawZ[d][k];
                step.emaZ[d][k] = v;
                eSq += v * v;
            }
            const float invE = 1.f / std::max(1e-8f, std::sqrt(eSq));
            for (int k = 0; k < 64; ++k) step.emaZ[d][k] *= invE;
        }
        computeAttractorFromZ(step.emaZ[d].data(), step.pos3[d].data());
    }

    m_steps.push_back(std::move(step));
    if (static_cast<int>(m_steps.size()) > kMaxSteps) {
        m_steps.erase(m_steps.begin());
        m_playT = std::max(0.0, m_playT - 1.0);
    }

    if (m_liveFollow && !m_playingFlight) {
        m_playT = double(m_steps.size() - 1);
    }
    rebuildTokenList();
    syncFrame(true);
    update();
}

void XenobraneFlightItem::rebuildAllEma() {
    if (!m_pack || m_steps.empty()) return;
    const float beta = float(m_emaBeta);
    for (std::size_t t = 0; t < m_steps.size(); ++t) {
        for (int d = 0; d < 4; ++d) {
            if (t == 0 || beta < 0.01f) {
                m_steps[t].emaZ[d] = m_steps[t].rawZ[d];
            } else {
                const auto &prev = m_steps[t - 1].emaZ[d];
                float eSq = 0.f;
                for (int k = 0; k < 64; ++k) {
                    const float v = beta * prev[k] + (1.f - beta) * m_steps[t].rawZ[d][k];
                    m_steps[t].emaZ[d][k] = v;
                    eSq += v * v;
                }
                const float invE = 1.f / std::max(1e-8f, std::sqrt(eSq));
                for (int k = 0; k < 64; ++k) m_steps[t].emaZ[d][k] *= invE;
            }
            computeAttractorFromZ(m_steps[t].emaZ[d].data(), m_steps[t].pos3[d].data());
        }
    }
}

void XenobraneFlightItem::rebuildTokenList() {
    QVariantList list;
    const int n = static_cast<int>(m_steps.size());
    const int start = std::max(0, n - 120);
    list.reserve(n - start);
    for (int i = start; i < n; ++i) {
        QVariantMap m;
        m["idx"] = i;
        m["tok"] = cleanTokChip(m_steps[i].tokText);
        m["thinking"] = m_steps[i].inThinking;
        m["prefill"] = m_steps[i].isPrefill;
        list.push_back(m);
    }
    m_flightTokens = list;
}

void XenobraneFlightItem::syncFrame(bool forceUi) {
    if (!m_pack) return;
    const auto &pk = *m_pack;
    const int C = pk.numConcepts;

    if (m_canopyDirty) rebuildCanopyGrid();

    if (m_steps.empty()) {
        // Ambient idle state: gently showcase the frozen 6-family continent topography!
        for (int g = 0; g < kNGrid; ++g) {
            m_curZAct[g] = m_curZCan[g] * 0.42f;
        }
        m_top10.clear();
        m_topConcepts.clear();
        m_hudTitle = QString("Xenobrane Activation Flight · %1 · Ready for live NemoChonk-95B tokens")
                         .arg(pk.isLiveFit ? "Live Plato's Key" : "Bootstrap");
        m_stepLabel = QString("Idle · D%1 (Block %2)")
                          .arg(int(std::round(m_depthT)))
                          .arg(pk.tapBlocks[std::clamp(int(std::round(m_depthT)), 0, 3)]);
        m_terrainDirty = true;
        if (forceUi) emit flightChanged();
        return;
    }

    const int nT = static_cast<int>(m_steps.size());
    const double clampedT = std::clamp(m_playT, 0.0, double(nT - 1));
    const double clampedD = std::clamp(m_depthT, 0.0, 3.0);

    const int t0 = std::clamp(int(std::floor(clampedT)), 0, nT - 1);
    const int t1 = std::min(nT - 1, t0 + 1);
    const float ut = float(clampedT - double(t0));

    const int d0 = std::clamp(int(std::floor(clampedD)), 0, 3);
    const int d1 = std::min(3, d0 + 1);
    const float ud = float(clampedD - double(d0));

    // Bilinear spherical interpolation in 64-D Xenobrane space
    float curZ[64];
    float sq = 0.f;
    for (int k = 0; k < 64; ++k) {
        const float v0 = m_steps[t0].emaZ[d0][k] * (1.f - ut) + m_steps[t1].emaZ[d0][k] * ut;
        const float v1 = m_steps[t0].emaZ[d1][k] * (1.f - ut) + m_steps[t1].emaZ[d1][k] * ut;
        const float v = v0 * (1.f - ud) + v1 * ud;
        curZ[k] = v;
        sq += v * v;
    }
    const float inv = 1.f / std::max(1e-8f, std::sqrt(sq));
    for (int k = 0; k < 64; ++k) curZ[k] *= inv;

    // Exact cosine resonance across all 1,000 Xenobrane concepts!
    float meanR = 0.f;
    for (int i = 0; i < C; ++i) {
        const float *u = pk.uXeno.data() + i * 64;
        float dot = 0.f;
        for (int k = 0; k < 64; ++k) dot += u[k] * curZ[k];
        m_rawSims[i] = dot;
        meanR += dot;
    }
    meanR /= float(C);

    float maxEx = 0.08f;
    for (int i = 0; i < C; ++i) {
        const float ex = std::max(0.f, m_rawSims[i] - meanR);
        m_curRes[i] = ex;
        if (ex > maxEx) maxEx = ex;
    }
    for (int i = 0; i < C; ++i) {
        m_curRes[i] = std::pow(m_curRes[i] / maxEx, 1.35f);
    }

    evalAdaptiveField(m_curRes, float(m_fmriSharpness), m_curZAct);
    float mxA = 0.25f;
    for (float v : m_curZAct) mxA = std::max(mxA, v);
    const float invA = 1.f / mxA;
    for (float &v : m_curZAct) v = std::min(1.08f, v * invA);

    // Bilinear beacon position
    float bx = 0.f, by = 0.f, bz = 0.f;
    for (int a = 0; a < 3; ++a) {
        const float v0 = m_steps[t0].pos3[d0][a] * (1.f - ut) + m_steps[t1].pos3[d0][a] * ut;
        const float v1 = m_steps[t0].pos3[d1][a] * (1.f - ut) + m_steps[t1].pos3[d1][a] * ut;
        const float v = v0 * (1.f - ud) + v1 * ud;
        if (a == 0) bx = v; else if (a == 1) by = v; else bz = v;
    }
    const float bInv = 1.f / std::max(1e-8f, std::sqrt(bx * bx + by * by + bz * bz));
    m_curBeaconU3 = {bx * bInv, by * bInv, bz * bInv};

    // Top-10 Live Neuralese Mind Reader
    std::vector<int> order(static_cast<std::size_t>(C));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + std::min(10, C), order.end(),
                      [&](int a, int b) { return m_rawSims[a] > m_rawSims[b]; });
    m_top10.assign(order.begin(), order.begin() + std::min(10, C));

    QVariantList topList;
    const float denom = std::max(0.25f, m_rawSims[m_top10[0]]);
    for (int rank = 0; rank < static_cast<int>(m_top10.size()); ++rank) {
        const int id = m_top10[rank];
        const float v = m_rawSims[id];
        QVariantMap m;
        m["rank"] = rank + 1;
        m["name"] = pk.concepts[id].name;
        m["domain"] = pk.concepts[id].domain;
        m["cos"] = double(v);
        m["pct"] = double(clampf(v / denom, 0.04f, 1.0f));
        m["color"] = rank < 3 ? "#e85d75" : (rank < 6 ? "#e4b267" : "#b86b7a");
        topList.push_back(m);
    }
    m_topConcepts = topList;

    const int dRnd = std::clamp(int(std::round(clampedD)), 0, 3);
    const QString tokClean = cleanTokChip(m_steps[t0].tokText);
    const QString phaseTag = m_steps[t0].isPrefill ? "PREFILL" : (m_steps[t0].inThinking ? "THINK" : "ANS");
    m_stepLabel = QString("Tok %1/%2 \"%3\" · D%4 (L%5) · %6")
                      .arg(t0 + 1).arg(nT).arg(tokClean).arg(dRnd).arg(pk.tapBlocks[dRnd]).arg(phaseTag);
    m_hudTitle = QString("[D%1·L%2 %3] \"%4\" → Peak: %5 (cos=%6)")
                     .arg(dRnd).arg(pk.tapBlocks[dRnd]).arg(phaseTag).arg(tokClean)
                     .arg(pk.concepts[m_top10[0]].name)
                     .arg(m_rawSims[m_top10[0]], 0, 'f', 2);

    m_terrainDirty = true;
    if (forceUi) emit flightChanged();
}

void XenobraneFlightItem::setWrapGlobe(bool v) {
    const double tgt = v ? 1.0 : 0.0;
    if (std::abs(m_wrapTarget - tgt) < 0.01) return;
    m_wrapTarget = tgt;
    if (v) {
        m_pitch = 0.28;
        m_zoom = 1.28;
        m_autoSpin = true;
    } else {
        m_yaw = -0.22;
        m_pitch = 0.76;
        m_zoom = 1.06;
        m_autoSpin = false;
    }
    emit viewChanged();
    update();
}

void XenobraneFlightItem::toggleWrapGlobe() { setWrapGlobe(!wrapGlobe()); }

void XenobraneFlightItem::setCameraPreset(const QString &preset) {
    if (preset == "iso") {
        m_yaw = -0.22; m_pitch = 0.76; m_zoom = 1.06;
    } else if (preset == "top") {
        m_yaw = 0.0; m_pitch = 1.50; m_zoom = 1.08;
    } else {
        m_yaw = 0.0; m_pitch = 0.16; m_zoom = 1.14;
    }
    update();
}

void XenobraneFlightItem::setDepthT(double v) {
    v = std::clamp(v, 0.0, 3.0);
    if (std::abs(m_depthT - v) < 1e-4) return;
    m_depthT = v;
    syncFrame(true);
    update();
}

void XenobraneFlightItem::setEmaBeta(double v) {
    v = std::clamp(v, 0.0, 0.85);
    if (std::abs(m_emaBeta - v) < 1e-4) return;
    m_emaBeta = v;
    rebuildAllEma();
    syncFrame(true);
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setFmriSharpness(double v) {
    v = std::clamp(v, 3.0, 24.0);
    if (std::abs(m_fmriSharpness - v) < 1e-4) return;
    m_fmriSharpness = v;
    m_canopyDirty = true;
    syncFrame(false);
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setFlightSpeed(double v) {
    v = std::clamp(v, 0.2, 3.5);
    if (std::abs(m_flightSpeed - v) < 1e-4) return;
    m_flightSpeed = v;
    emit viewChanged();
}

void XenobraneFlightItem::setWireBoldness(double v) {
    v = std::clamp(v, 0.3, 3.5);
    if (std::abs(m_wireBoldness - v) < 1e-4) return;
    m_wireBoldness = v;
    emit viewChanged();
    update();
}

void XenobraneFlightItem::setShowRibbon(bool v) { if (m_showRibbon != v) { m_showRibbon = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setShowOrbit(bool v) { if (m_showOrbit != v) { m_showOrbit = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setShowWire(bool v) { if (m_showWire != v) { m_showWire = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setAutoSpin(bool v) { if (m_autoSpin != v) { m_autoSpin = v; emit viewChanged(); update(); } }
void XenobraneFlightItem::setLoopPlayback(bool v) { if (m_loopPlayback != v) { m_loopPlayback = v; emit viewChanged(); } }

void XenobraneFlightItem::setLiveFollow(bool v) {
    if (m_liveFollow == v) return;
    m_liveFollow = v;
    if (m_liveFollow && !m_steps.empty()) {
        m_playingFlight = false;
        m_playT = double(m_steps.size() - 1);
        syncFrame(true);
    } else {
        emit flightChanged();
    }
    update();
}

void XenobraneFlightItem::setPlayT(double v) {
    if (m_steps.empty()) return;
    v = std::clamp(v, 0.0, double(m_steps.size() - 1));
    if (std::abs(m_playT - v) < 1e-4) return;
    m_playT = v;
    m_liveFollow = (v >= double(m_steps.size()) - 1.05);
    syncFrame(true);
    update();
}

void XenobraneFlightItem::togglePlayFlight() {
    if (m_steps.size() < 2) return;
    m_playingFlight = !m_playingFlight;
    if (m_playingFlight) {
        m_playingOrbit = false;
        m_liveFollow = false;
        if (m_playT >= double(m_steps.size()) - 1.05) m_playT = 0.0;
    }
    emit flightChanged();
    update();
}

void XenobraneFlightItem::togglePlayOrbit() {
    if (m_steps.empty()) return;
    m_playingOrbit = !m_playingOrbit;
    if (m_playingOrbit) {
        m_playingFlight = false;
        if (m_depthT >= 2.95) m_depthT = 0.0;
    }
    emit flightChanged();
    update();
}

void XenobraneFlightItem::jumpToToken(int idx) {
    if (m_steps.empty()) return;
    m_playingFlight = false;
    m_playT = std::clamp(double(idx), 0.0, double(m_steps.size() - 1));
    m_liveFollow = (idx >= static_cast<int>(m_steps.size()) - 1);
    syncFrame(true);
    update();
}

void XenobraneFlightItem::clearFlight() {
    m_steps.clear();
    m_lastIngestedPos = -1;
    m_playingFlight = false;
    m_playingOrbit = false;
    m_playT = 0.0;
    m_flightTokens.clear();
    syncFrame(true);
    update();
}

void XenobraneFlightItem::tickAnimation() {
    if (!isVisible()) return;
    constexpr double dt = 0.016;
    m_animSec += dt;
    bool needUpdate = !m_steps.empty();  // beacon pulse when flight active
    bool dirtyFrame = false;

    if (m_playingFlight && m_steps.size() > 1) {
        m_playT += dt * 2.4 * m_flightSpeed;
        if (m_playT >= double(m_steps.size() - 1)) {
            if (m_loopPlayback) m_playT = 0.0;
            else {
                m_playT = double(m_steps.size() - 1);
                m_playingFlight = false;
            }
        }
        dirtyFrame = true;
    }
    if (m_playingOrbit && !m_steps.empty()) {
        m_depthT += dt * 1.1 * m_flightSpeed;
        if (m_depthT >= 3.0) {
            if (m_loopPlayback) m_depthT = 0.0;
            else {
                m_depthT = 3.0;
                m_playingOrbit = false;
            }
        }
        dirtyFrame = true;
    }
    if (dirtyFrame) {
        syncFrame(true);
        needUpdate = true;
    }
    if (std::abs(m_wrapAmt - m_wrapTarget) > 0.001) {
        const double s = m_wrapTarget > m_wrapAmt ? 1.0 : -1.0;
        m_wrapAmt = std::clamp(m_wrapAmt + s * dt * 2.4, 0.0, 1.0);
        needUpdate = true;
    }
    if (m_autoSpin && !m_dragging) {
        m_yaw += dt * 0.26;
        needUpdate = true;
    }
    if (needUpdate) update();
}

void XenobraneFlightItem::mapWorldPos(float lonN, float latN, float h, float lift, float wAmt,
                                      float &wx, float &wy, float &wz) const {
    const float fx = lonN * kSX;
    const float fy = kYBase + lift + h * kHScale;
    const float fz = latN * kSZ;
    if (wAmt < 1e-4f) {
        wx = fx; wy = fy; wz = fz;
        return;
    }
    const float lon = lonN * kPi;
    const float lat = latN * kLatScale;
    const float cl = std::cos(lat);
    const float rad = 0.72f + h * 0.56f + lift * 0.50f;
    const float sx = rad * cl * std::cos(lon);
    const float sy = rad * std::sin(lat);
    const float sz = rad * cl * std::sin(lon);
    if (wAmt > 0.9999f) {
        wx = sx; wy = sy; wz = sz;
        return;
    }
    wx = fx + (sx - fx) * wAmt;
    wy = fy + (sy - fy) * wAmt;
    wz = fz + (sz - fz) * wAmt;
}

void XenobraneFlightItem::rotWorld(float wx, float wy, float wz, float &rx, float &ry, float &rz) const {
    const float cy = std::cos(float(m_yaw)), sy = std::sin(float(m_yaw));
    const float cp = std::cos(float(m_pitch)), sp = std::sin(float(m_pitch));
    const float x1 = wx * cy - wz * sy;
    const float z1 = wx * sy + wz * cy;
    rx = x1;
    ry = wy * cp - z1 * sp;
    rz = wy * sp + z1 * cp;
}

bool XenobraneFlightItem::projectPt(float rx, float ry, float rz, float W, float H, float wAmt,
                                    float &sx, float &sy, float &zDepth) const {
    if (rz > 4.9f) return false;
    const float persp = 5.4f / (5.4f - rz);
    const float sc = std::min(W, H) * 0.305f * float(m_zoom) * persp;
    const float cyOff = 0.54f + (0.50f - 0.54f) * wAmt;
    sx = W * 0.5f + rx * sc;
    sy = H * cyOff - ry * sc;
    zDepth = rz;  // Larger rz = closer to viewer!
    return true;
}

void XenobraneFlightItem::rasterizeTerrain(int W, int H, float wEase) {
    // Deep-space radial gradient backdrop
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const float cx = W * 0.5f, cy = H * 0.44f;
    const float invR = 1.f / std::max(1.f, std::min(W, H) * 0.72f);
    for (int y = 0; y < H; ++y) {
        std::uint32_t *row = bits + y * W;
        const float dy = (y - cy) * invR;
        for (int x = 0; x < W; ++x) {
            const float dx = (x - cx) * invR;
            const float d = std::min(1.f, std::sqrt(dx * dx + dy * dy));
            const int r = int(32.f + (12.f - 32.f) * d);
            const int g = int(11.f + (5.f - 11.f) * d);
            const int b = int(16.f + (7.f - 16.f) * d);
            row[x] = 0xFF000000u | (std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) | std::uint32_t(b);
        }
    }
    std::fill(m_zbuf.begin(), m_zbuf.end(), -1e9f);
    if (!m_pack) return;

    struct Vtx {
        float sx, sy, rz;
        float r, g, b, h;
        bool ok;
    };
    std::vector<Vtx> verts(kNGrid);

    const float dx = 2.f / float(kNLon - 1);
    const float dy = 2.f / float(kNLat - 1);
    const float cyaw = std::cos(float(m_yaw)), syaw = std::sin(float(m_yaw));
    const float cpitch = std::cos(float(m_pitch)), spitch = std::sin(float(m_pitch));

    for (int j = 0; j < kNLat; ++j) {
        const float latN = -1.f + 2.f * float(j) / float(kNLat - 1);
        const int jm = std::max(0, j - 1), jp = std::min(kNLat - 1, j + 1);
        const float lat = latN * kLatScale;
        const float cl = std::cos(lat), sl = std::sin(lat);

        for (int i = 0; i < kNLon; ++i) {
            const float lonN = -1.f + 2.f * float(i) / float(kNLon - 1);
            const int im = std::max(0, i - 1), ip = std::min(kNLon - 1, i + 1);
            const int g = j * kNLon + i;
            const float zb = m_curZAct[g];
            const float dLon = (m_curZAct[j * kNLon + ip] - m_curZAct[j * kNLon + im]) / (float(ip - im) * dx);
            const float dLat = (m_curZAct[jp * kNLon + i] - m_curZAct[jm * kNLon + i]) / (float(jp - jm) * dy);

            // Flat & Spherical blended position + analytical surface normal
            float wx, wy, wz;
            mapWorldPos(lonN, latN, zb, 0.f, wEase, wx, wy, wz);

            const float nFx = -(dLon * kHScale / kSX), nFy = 1.f, nFz = -(dLat * kHScale / kSZ);
            const float invNF = 1.f / std::sqrt(nFx * nFx + nFy * nFy + nFz * nFz);
            float nX = nFx * invNF, nY = nFy * invNF, nZ = nFz * invNF;

            if (wEase > 1e-4f) {
                const float lon = lonN * kPi;
                const float co = std::cos(lon), so = std::sin(lon);
                const float eRx = cl * co, eRy = sl, eRz = cl * so;
                const float eLonX = -so, eLonZ = co;
                const float eLatX = -sl * co, eLatY = cl, eLatZ = -sl * so;
                const float rad = 0.72f + zb * 0.56f;
                const float kLon = dLon * (0.56f / kPi) / std::max(0.16f, rad * cl);
                const float kLat = dLat * (0.56f / kLatScale) / rad;
                float nSx = eRx - kLon * eLonX - kLat * eLatX;
                float nSy = eRy - kLat * eLatY;
                float nSz = eRz - kLon * eLonZ - kLat * eLatZ;
                const float invNS = 1.f / std::max(1e-6f, std::sqrt(nSx * nSx + nSy * nSy + nSz * nSz));
                nSx *= invNS; nSy *= invNS; nSz *= invNS;
                nX = nX + (nSx - nX) * wEase;
                nY = nY + (nSy - nY) * wEase;
                nZ = nZ + (nSz - nZ) * wEase;
            }

            // Rotate position & normal
            const float x1 = wx * cyaw - wz * syaw;
            const float z1 = wx * syaw + wz * cyaw;
            const float ry = wy * cpitch - z1 * spitch;
            const float rz = wy * spitch + z1 * cpitch;

            const float nx1 = nX * cyaw - nZ * syaw;
            const float nz1 = nX * syaw + nZ * cyaw;
            const float nry = nY * cpitch - nz1 * spitch;
            const float nrz = nY * spitch + nz1 * cpitch;

            Vtx &v = verts[g];
            v.ok = projectPt(x1, ry, rz, float(W), float(H), wEase, v.sx, v.sy, v.rz);
            v.h = zb;
            shadeVertex(zb, nx1, nry, nrz, v.r, v.g, v.b);
        }
    }

    auto drawTri = [&](const Vtx &a, const Vtx &b, const Vtx &c) {
        if (!a.ok || !b.ok || !c.ok) return;
        const float minX = std::min({a.sx, b.sx, c.sx});
        const float maxX = std::max({a.sx, b.sx, c.sx});
        const float minY = std::min({a.sy, b.sy, c.sy});
        const float maxY = std::max({a.sy, b.sy, c.sy});
        const int x0 = std::max(0, int(std::floor(minX)));
        const int x1 = std::min(W - 1, int(std::ceil(maxX)));
        const int y0 = std::max(0, int(std::floor(minY)));
        const int y1 = std::min(H - 1, int(std::ceil(maxY)));
        if (x0 > x1 || y0 > y1) return;

        const float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
        if (std::abs(area) < 1e-4f) return;
        const float invArea = 1.f / area;

        for (int y = y0; y <= y1; ++y) {
            const float py = float(y) + 0.5f;
            std::uint32_t *row = bits + y * W;
            float *zrow = m_zbuf.data() + y * W;
            for (int x = x0; x <= x1; ++x) {
                const float px = float(x) + 0.5f;
                const float w0 = ((b.sx - px) * (c.sy - py) - (b.sy - py) * (c.sx - px)) * invArea;
                if (w0 < -1e-4f) continue;
                const float w1 = ((c.sx - px) * (a.sy - py) - (c.sy - py) * (a.sx - px)) * invArea;
                if (w1 < -1e-4f) continue;
                const float w2 = 1.f - w0 - w1;
                if (w2 < -1e-4f) continue;

                const float z = w0 * a.rz + w1 * b.rz + w2 * c.rz;
                if (z <= zrow[x]) continue;
                zrow[x] = z;
                const float ph = w0 * a.h + w1 * b.h + w2 * c.h;
                const float frac = ph * 10.f + 0.5f - std::floor(ph * 10.f + 0.5f);
                const float cl = 1.f - smoothstepf(0.f, 0.055f, std::abs(frac - 0.5f));
                const float dark = 1.f - 0.26f * cl;
                const int cr = int(clampf((w0 * a.r + w1 * b.r + w2 * c.r) * dark, 0.f, 1.f) * 255.f);
                const int cg = int(clampf((w0 * a.g + w1 * b.g + w2 * c.g) * dark, 0.f, 1.f) * 255.f);
                const int cb = int(clampf((w0 * a.b + w1 * b.b + w2 * c.b) * dark, 0.f, 1.f) * 255.f);
                row[x] = 0xFF000000u | (std::uint32_t(cr) << 16) | (std::uint32_t(cg) << 8) | std::uint32_t(cb);
            }
        }
    };

    for (int j = 0; j < kNLat - 1; ++j) {
        for (int i = 0; i < kNLon - 1; ++i) {
            const int a = j * kNLon + i;
            const int b = a + 1;
            const int c = a + kNLon;
            const int d = c + 1;
            drawTri(verts[a], verts[c], verts[b]);
            drawTri(verts[b], verts[c], verts[d]);
        }
    }
}

void XenobraneFlightItem::rasterizeWireframe(int W, int H, float wEase) {
    if (!m_pack || !m_showWire) return;
    auto *bits = reinterpret_cast<std::uint32_t *>(m_fb.bits());
    const int alpha = std::clamp(int((0.18 + 0.19 * m_wireBoldness) * 255.0), 30, 215);
    const int thick = m_wireBoldness >= 2.0 ? 1 : 0;

    auto drawSeg = [&](float lon0, float lat0, float h0, float lon1, float lat1, float h1) {
        float wx0, wy0, wz0, rx0, ry0, rz0, sx0, sy0, zd0;
        float wx1, wy1, wz1, rx1, ry1, rz1, sx1, sy1, zd1;
        // Elevated cyan Xenobrane continent canopy wireframe
        const float lift0 = 0.14f, lift1 = 0.14f;
        mapWorldPos(lon0, lat0, h0 * 0.52f, lift0, wEase, wx0, wy0, wz0);
        mapWorldPos(lon1, lat1, h1 * 0.52f, lift1, wEase, wx1, wy1, wz1);
        rotWorld(wx0, wy0, wz0, rx0, ry0, rz0);
        rotWorld(wx1, wy1, wz1, rx1, ry1, rz1);
        if (!projectPt(rx0, ry0, rz0, float(W), float(H), wEase, sx0, sy0, zd0) ||
            !projectPt(rx1, ry1, rz1, float(W), float(H), wEase, sx1, sy1, zd1)) {
            return;
        }
        const float dx = sx1 - sx0, dy = sy1 - sy0;
        const int steps = std::max(1, int(std::ceil(std::max(std::abs(dx), std::abs(dy)))));
        if (steps > W + H) return;
        const float inv = 1.f / float(steps);
        for (int s = 0; s <= steps; ++s) {
            const float t = float(s) * inv;
            const int x = int(sx0 + dx * t + 0.5f);
            const int y = int(sy0 + dy * t + 0.5f);
            const float z = zd0 + (zd1 - zd0) * t + 0.03f;
            if (x < 0 || x >= W || y < 0 || y >= H) continue;
            if (z >= m_zbuf[y * W + x]) {
                blendPixel(&bits[y * W + x], 232, 184, 130, alpha);
                if (thick && x + 1 < W) {
                    blendPixel(&bits[y * W + x + 1], 232, 184, 130, alpha / 2);
                }
            }
        }
    };

    constexpr int kWLon = 37;
    constexpr int kWLat = 19;
    for (int jw = 0; jw < kWLat; ++jw) {
        const int j = int(std::round(double(jw) * (kNLat - 1) / (kWLat - 1)));
        const float latN = -1.f + 2.f * float(j) / float(kNLat - 1);
        for (int iw = 0; iw < kWLon - 1; ++iw) {
            const int i0 = int(std::round(double(iw) * (kNLon - 1) / (kWLon - 1)));
            const int i1 = int(std::round(double(iw + 1) * (kNLon - 1) / (kWLon - 1)));
            drawSeg(-1.f + 2.f * float(i0) / float(kNLon - 1), latN, m_curZCan[j * kNLon + i0],
                    -1.f + 2.f * float(i1) / float(kNLon - 1), latN, m_curZCan[j * kNLon + i1]);
        }
    }
    for (int iw = 0; iw < kWLon; ++iw) {
        const int i = int(std::round(double(iw) * (kNLon - 1) / (kWLon - 1)));
        const float lonN = -1.f + 2.f * float(i) / float(kNLon - 1);
        for (int jw = 0; jw < kWLat - 1; ++jw) {
            const int j0 = int(std::round(double(jw) * (kNLat - 1) / (kWLat - 1)));
            const int j1 = int(std::round(double(jw + 1) * (kNLat - 1) / (kWLat - 1)));
            drawSeg(lonN, -1.f + 2.f * float(j0) / float(kNLat - 1), m_curZCan[j0 * kNLon + i],
                    lonN, -1.f + 2.f * float(j1) / float(kNLat - 1), m_curZCan[j1 * kNLon + i]);
        }
    }
}

void XenobraneFlightItem::paint(QPainter *painter) {
    const int W = std::max(1, int(std::round(width())));
    const int H = std::max(1, int(std::round(height())));
    if (m_fb.width() != W || m_fb.height() != H) {
        m_fb = QImage(W, H, QImage::Format_ARGB32_Premultiplied);
        m_zbuf.resize(static_cast<std::size_t>(W * H));
    }

    const float wEase = float(m_wrapAmt * m_wrapAmt * (3.0 - 2.0 * m_wrapAmt));

    // PASS 1 & 2: Z-buffered Phong fMRI Terrain + Cyan Xenobrane Continent Wireframe
    rasterizeTerrain(W, H, wEase);
    rasterizeWireframe(W, H, wEase);
    painter->drawImage(0, 0, m_fb);

    if (!m_pack) {
        painter->setPen(QColor("#a3828a"));
        painter->setFont(QFont("monospace", 11));
        painter->drawText(QRectF(0, 0, W, H), Qt::AlignCenter, m_statusText);
        return;
    }

    painter->setRenderHint(QPainter::Antialiasing, true);
    const auto &pk = *m_pack;
    const int nT = static_cast<int>(m_steps.size());
    const int dIdx = std::clamp(int(std::round(m_depthT)), 0, 3);
    const int tCur = nT > 0 ? std::clamp(int(std::floor(m_playT)), 0, nT - 1) : -1;

    // PASS 3A: Gold Token-by-Token Flight Ribbon (Token 0 -> playT) + Pulsing Spacecraft Beacon
    if (m_showRibbon && nT > 0) {
        bool hasPrev = false;
        QPointF prevP;
        float prevLon = 0.f;
        for (int t = 0; t <= tCur; ++t) {
            const auto &u3 = m_steps[t].pos3[dIdx];
            float ln, lt;
            unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
            const float hS = sampleGrid(m_curZAct, ln, lt);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(ln, lt, hS, 0.12f, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) { hasPrev = false; continue; }
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) { hasPrev = false; continue; }

            const QPointF pp(sx, sy);
            if (hasPrev && (wEase > 0.5f || std::abs(ln - prevLon) < 0.95f)) {
                const float age = float(t + 1) / float(tCur + 1);
                QColor col(251, 191, 36, int((0.22f + 0.72f * age) * 255.f));
                painter->setPen(QPen(col, 1.2 + 2.2 * age, Qt::SolidLine, Qt::RoundCap));
                painter->drawLine(prevP, pp);
            }
            painter->setPen(Qt::NoPen);
            painter->setBrush(QColor(253, 224, 71, 175));
            painter->drawEllipse(pp, 2.2, 2.2);
            prevP = pp;
            prevLon = ln;
            hasPrev = true;
        }

        // Connect to fractional continuous spacecraft beacon
        float bln, blt;
        unitToLonLat(m_curBeaconU3[0], m_curBeaconU3[1], m_curBeaconU3[2], bln, blt);
        const float bhS = sampleGrid(m_curZAct, bln, blt);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(bln, blt, bhS, 0.14f, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if ((wEase < 0.55f || rz > -0.05f) && projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) {
            const QPointF bp(sx, sy);
            if (hasPrev && (wEase > 0.5f || std::abs(bln - prevLon) < 0.95f)) {
                painter->setPen(QPen(QColor("#fef08a"), 3.0, Qt::SolidLine, Qt::RoundCap));
                painter->drawLine(prevP, bp);
            }
            const double pulse = 7.5 + 2.6 * std::sin(m_animSec * 8.0);
            painter->setBrush(Qt::NoBrush);
            painter->setPen(QPen(QColor(253, 224, 71, 170), 2.0));
            painter->drawEllipse(bp, pulse, pulse);
            painter->setBrush(Qt::white);
            painter->setPen(QPen(QColor("#f59e0b"), 2.0));
            painter->drawEllipse(bp, 4.5, 4.5);
        }
    }

    // PASS 3B: Violet Depth-Orbit Spiral (D0 L9 -> D1 L19 -> D2 L29 -> D3 L39 at current token!)
    if (m_showOrbit && tCur >= 0) {
        bool hasPrev = false;
        QPointF prevO;
        float prevLonO = 0.f;
        QFont orbFont("monospace", 8, QFont::Bold);
        painter->setFont(orbFont);
        for (int d = 0; d < 4; ++d) {
            const auto &u3 = m_steps[tCur].pos3[d];
            float ln, lt;
            unitToLonLat(u3[0], u3[1], u3[2], ln, lt);
            const float hS = sampleGrid(m_curZAct, ln, lt);
            float wx, wy, wz, rx, ry, rz, sx, sy, zd;
            mapWorldPos(ln, lt, hS, 0.18f + d * 0.025f, wEase, wx, wy, wz);
            rotWorld(wx, wy, wz, rx, ry, rz);
            if (wEase > 0.55f && rz < -0.05f) { hasPrev = false; continue; }
            if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) { hasPrev = false; continue; }

            const QPointF pp(sx, sy);
            if (hasPrev && (wEase > 0.5f || std::abs(ln - prevLonO) < 0.95f)) {
                const bool lit = double(d) <= m_depthT + 0.05;
                painter->setPen(QPen(lit ? QColor("#e879a8") : QColor(232, 121, 168, 95),
                                     lit ? 2.4 : 1.2, Qt::SolidLine, Qt::RoundCap));
                painter->drawLine(prevO, pp);
            }
            painter->setPen(Qt::NoPen);
            painter->setBrush(d == dIdx ? QColor("#ff9ec4") : QColor("#e879a8"));
            painter->drawEllipse(pp, d == dIdx ? 4.4 : 2.8, d == dIdx ? 4.4 : 2.8);
            if (d == 0 || d == 3) {
                painter->setPen(QColor("#ffd6e7"));
                painter->drawText(pp + QPointF(6, -4), QString("D%1").arg(d));
            }
            prevO = pp;
            prevLonO = ln;
            hasPrev = true;
        }
    }

    // PASS 3C: Top-10 Hot Concept Peaks + Non-Overlapping Callout Badges
    m_hoverPts.clear();
    std::vector<QRectF> placed;
    QFont lblFont("monospace", 8, QFont::DemiBold);
    painter->setFont(lblFont);
    QFontMetrics fm(lblFont);

    for (int rank = 0; rank < static_cast<int>(m_top10.size()); ++rank) {
        const int id = m_top10[rank];
        const float hS = sampleGrid(m_curZAct, pk.lon[id], pk.lat[id]);
        float wx, wy, wz, rx, ry, rz, sx, sy, zd;
        mapWorldPos(pk.lon[id], pk.lat[id], hS, 0.02f, wEase, wx, wy, wz);
        rotWorld(wx, wy, wz, rx, ry, rz);
        if (wEase > 0.55f && rz < 0.05f) continue;
        if (!projectPt(rx, ry, rz, float(W), float(H), wEase, sx, sy, zd)) continue;

        m_hoverPts.push_back(HoverPt{sx, sy, id, m_rawSims[id]});
        painter->setPen(Qt::NoPen);
        painter->setBrush(rank < 3 ? QColor("#f472b6") : QColor("#fde047"));
        painter->drawEllipse(QPointF(sx, sy), rank < 3 ? 4.2 : 3.0, rank < 3 ? 4.2 : 3.0);

        if (sx < 14 || sx > W - 150 || sy < 52 || sy > H - 46) continue;
        const QString txt = QString("%1. %2").arg(rank + 1).arg(pk.concepts[id].name.left(24));
        const double tw = fm.horizontalAdvance(txt) + 10.0;
        const double th = 16.0;
        const QRectF box(sx + 8.0, sy - 8.0, tw, th);
        bool overlaps = false;
        for (const auto &ex : placed) {
            if (box.adjusted(-4, -3, 4, 3).intersects(ex)) {
                overlaps = true;
                break;
            }
        }
        if (overlaps) continue;
        placed.push_back(box);

        painter->setBrush(QColor(22, 10, 14, 232));
        painter->setPen(QPen(rank < 3 ? QColor("#e85d75") : QColor("#e4b267"), rank < 3 ? 1.3 : 0.9));
        painter->drawRoundedRect(box, 3.0, 3.0);
        painter->setPen(rank < 3 ? QColor("#ffd6dc") : QColor("#fce8b8"));
        painter->drawText(box.adjusted(5, 0, -4, 0), Qt::AlignVCenter | Qt::AlignLeft, txt);
    }
}

void XenobraneFlightItem::hoverMoveEvent(QHoverEvent *event) {
    m_hoverPos = event->position();
    if (!m_pack) return;
    int best = -1;
    float bestD2 = 169.f;
    for (int i = 0; i < static_cast<int>(m_hoverPts.size()); ++i) {
        const float dx = m_hoverPts[i].sx - float(m_hoverPos.x());
        const float dy = m_hoverPts[i].sy - float(m_hoverPos.y());
        const float d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
            bestD2 = d2;
            best = i;
        }
    }
    QString next;
    if (best >= 0) {
        const auto &hp = m_hoverPts[best];
        const auto &c = m_pack->concepts[hp.conceptId];
        next = QString("%1  ·  %2  ·  cos %3%4")
                   .arg(c.fullName, c.domain, hp.cosVal >= 0.f ? "+" : "")
                   .arg(hp.cosVal, 0, 'f', 3);
    }
    if (next != m_hoverText) {
        m_hoverText = next;
        emit hoverChanged();
    }
}

void XenobraneFlightItem::hoverLeaveEvent(QHoverEvent *) {
    if (!m_hoverText.isEmpty()) {
        m_hoverText.clear();
        emit hoverChanged();
    }
}

void XenobraneFlightItem::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        m_dragging = true;
        m_lastMouse = event->position();
    }
}

void XenobraneFlightItem::mouseMoveEvent(QMouseEvent *event) {
    if (!m_dragging) return;
    const QPointF cur = event->position();
    const QPointF delta = cur - m_lastMouse;
    m_lastMouse = cur;
    m_yaw += delta.x() * 0.007;
    const double minP = m_wrapAmt > 0.3 ? -1.45 : 0.05;
    m_pitch = std::clamp(m_pitch + delta.y() * 0.007, minP, 1.53);
    update();
}

void XenobraneFlightItem::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) m_dragging = false;
}

void XenobraneFlightItem::wheelEvent(QWheelEvent *event) {
    const double factor = event->angleDelta().y() > 0 ? 1.09 : 0.92;
    m_zoom = std::clamp(m_zoom * factor, 0.55, 2.8);
    update();
}
