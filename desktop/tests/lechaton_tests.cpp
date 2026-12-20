#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QHoverEvent>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPainter>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QWheelEvent>
#include <QtTest/QtTest>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "backend.h"
#include "theme.h"
#include "xenobrane_flight.h"

class LeChatonTests : public QObject {
    Q_OBJECT

private slots:
    void themeParsesOmarchyAccent() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        QDir().mkpath(dir.path() + "/theme");
        QFile f(dir.path() + "/theme/colors.toml");
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("background = \"#11111b\"\naccent = \"#f472b6\"\n");
        f.close();

        Theme t(dir.path());
        QCOMPARE(t.accent(), QString("#f472b6"));
        QCOMPARE(t.accentForeground(), QString("black"));
    }

    void backendBuildsServeArgs() {
        const QString repoRoot = QDir(QStringLiteral(QT_TESTCASE_BUILDDIR "/../../..")).absolutePath();
        Backend b(repoRoot);
        b.setPort(8019);
        b.setGdpFp8(true);
        b.setLmHeadFp8(true);
        b.setSpecMtp(true);
        b.setMtpSteps(2);
        const QStringList args = b.buildServeArgs();
        QVERIFY(args.contains("--port"));
        QVERIFY(args.contains("8019"));
        QVERIFY(args.contains("--max-ctx"));
        QVERIFY(args.contains("1048576"));
        QVERIFY(args.contains("--gdp-fp8"));
        QVERIFY(args.contains("--lm-head-fp8"));
        QVERIFY(args.contains("--spec-mtp"));
        QVERIFY(args.contains("--mtp-steps"));
        QVERIFY(args.contains("2"));
        QVERIFY(args.contains("--tap-socket"));
        QVERIFY(b.autoThink());
        QVERIFY(args.contains("--auto-think"));
        b.setAutoThink(false);
        QVERIFY(b.buildServeArgs().contains("--no-auto-think"));
    }

    void liveOutputHubStateTransitions() {
        const QString repoRoot = QDir(QStringLiteral(QT_TESTCASE_BUILDDIR "/../../..")).absolutePath();
        Backend b(repoRoot);
        b.ingestLiveEvent("start", QJsonObject{
            {"req_id", 7},
            {"endpoint", "/v1/chat/completions"},
            {"status", "prefill"},
            {"prompt_preview", "Explain Hawking radiation"},
            {"prompt_tokens", 32},
        });
        QCOMPARE(b.liveRunCount(), 1);
        QCOMPARE(b.liveStatus(), QString("prefill"));
        QCOMPARE(b.liveReqId(), 7);
        QVERIFY(b.liveActive());

        b.ingestLiveEvent("delta", QJsonObject{
            {"req_id", 7},
            {"reasoning", "Consider event horizon pairs."},
            {"content", ""},
            {"gen_tokens", 5},
            {"decode_tps", 74.2},
        });
        QCOMPARE(b.liveStatus(), QString("generating"));
        QCOMPARE(b.liveReasoning(), QString("Consider event horizon pairs."));

        b.ingestLiveEvent("delta", QJsonObject{
            {"req_id", 7},
            {"reasoning", ""},
            {"content", "Hawking radiation arises from quantum fields near an event horizon."},
            {"gen_tokens", 18},
            {"decode_tps", 78.5},
        });
        QVERIFY(b.liveContent().contains("Hawking radiation"));

        b.ingestLiveEvent("finish", QJsonObject{
            {"req_id", 7},
            {"status", "done"},
            {"finish_reason", "stop"},
            {"gen_tokens", 18},
            {"decode_tps", 78.5},
        });
        QCOMPARE(b.liveStatus(), QString("done"));
        QVERIFY(!b.liveActive());
    }

    void xenobranePackLoadsAndRendersFlight() {
        const QString repoRoot = QDir(QStringLiteral(QT_TESTCASE_BUILDDIR "/../../..")).absolutePath();
        QString pack = repoRoot + "/results/xenobrane/nemochonk-nano-95b-fhk-xenobrane.bin";
        if (!QFileInfo::exists(pack)) {
            pack = repoRoot + "/results/xenobrane/nemochonk-nano-95b-xenobrane.bin";
        }
        if (!QFileInfo::exists(pack)) {
            QSKIP("Bootstrap Xenobrane pack not yet generated");
        }
        XenobraneFlightItem view;
        view.setSize(QSizeF(800, 480));
        view.setPackPath(pack);
        QVERIFY(view.loaded());
        QCOMPARE(view.numTaps(), 4);
        QCOMPARE(view.tapLabels().size(), 4);
        QVERIFY(std::abs(view.depthT() - 1.0) < 1e-4);
        QVERIFY(view.showAdjGhosts());
        QVERIFY(!view.fullStack());
        QVERIFY(!view.showDomainLabels());
        QVERIFY(!view.showPeakLabels());
        QVERIFY(std::abs(view.stackGap() - 0.38) < 1e-4);

        // Verify both 4-tap and 8-tap live stream ingestion work cleanly on a 4-tap pack
        std::vector<float> fakeTaps(4 * 3072, 0.f);
        for (int s = 0; s < 5; ++s) {
            for (int d = 0; d < 4; ++d) {
                for (int i = 0; i < 3072; ++i) {
                    fakeTaps[static_cast<std::size_t>(d * 3072 + i)] =
                        std::sin(0.013f * float(i + s * 37 + d * 19));
                }
            }
            view.ingestLiveTap(fakeTaps, 4, 3072, 1000 + s, QString("tok%1").arg(s), s, s < 2, false);
        }
        QCOMPARE(view.tokenCount(), 5);
        QCOMPARE(view.topConcepts().size(), 10);

        // Exercise Full Stack auto-spread, stepDepth, and hover-to-focus on active brane
        view.setCameraPreset("side_stack");
        view.toggleSweepLayers();
        QVERIFY(view.sweepingLayers());
        view.setDepthT(2.0);
        QVERIFY(!view.sweepingLayers());
        view.stepDepth(-0.5);
        QVERIFY(std::abs(view.depthT() - 1.5) < 1e-4);

        // Paint Flat Adjacent Ghosts, Flat Full Stack, hover active brane, and 3D Planet Concentric Shells
        QImage img(800, 480, QImage::Format_ARGB32_Premultiplied);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        view.setFullStack(true);
        QVERIFY(view.stackGap() >= 0.47);
        {
            QPainter p(&img);
            view.paint(&p);
        }

        // Send a hover event onto the active brane surface and verify spike focus populates hoverConcepts
        QHoverEvent hev(QEvent::HoverMove, QPointF(400.0, 260.0), QPointF(400.0, 260.0), QPointF(399.0, 260.0));
        QCoreApplication::sendEvent(&view, &hev);
        QVERIFY(!view.hoverText().isEmpty());
        QVERIFY(!view.hoverConcepts().isEmpty());
        {
            QPainter p(&img);
            view.paint(&p);
        }

        // Send a wheel event in Full Stack mode and verify it scrolls depthT!
        const double depthBeforeWheel = view.depthT();
        QWheelEvent wev(QPointF(400.0, 260.0), QPointF(400.0, 260.0), QPoint(0, 0), QPoint(0, 120),
                        Qt::NoButton, Qt::NoModifier, Qt::NoScrollPhase, false);
        QCoreApplication::sendEvent(&view, &wev);
        QVERIFY(view.depthT() > depthBeforeWheel + 0.1);

        view.setWrapGlobe(true);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        QVERIFY(!img.isNull());
    }

    void xenobrane10kEightTapCorticalStack() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        const QString packPath = dir.path() + "/synthetic-8tap-fhk-10k-xenobrane.bin";

        constexpr std::uint32_t C = 10000;
        constexpr std::uint32_t K = 64;
        constexpr std::uint32_t T = 8;
        constexpr std::uint32_t H = 128;

        const QStringList labels = {
            "V5_L5", "V11_L11p0", "V17_L17p0", "V23_L11p1",
            "V29_L17p1", "V35_L11p2", "V41_L17p2", "D3_final"
        };
        QJsonArray lblArr;
        for (const auto &l : labels) lblArr.push_back(l);

        QJsonArray domArr;
        for (int d = 0; d < 20; ++d) {
            domArr.push_back(QJsonObject{
                {"n", QString("Domain %1").arg(d)},
                {"c", "#38bdf8"},
                {"lon", -0.9 + 1.8 * (double(d) / 19.0)},
                {"lat", std::sin(double(d) * 0.7) * 0.75},
            });
        }

        QJsonArray cArr;
        for (std::uint32_t i = 0; i < C; ++i) {
            QString nm = QString("Concept_%1").arg(i);
            if (i == 4242) nm = "Quantum Chromodynamics";
            if (i == 7777) nm = "English Civil War";
            cArr.push_back(QJsonObject{
                {"n", nm},
                {"fn", nm},
                {"d", QString("Domain %1").arg(i % 20)},
                {"x", 1},
            });
        }

        const QByteArray metaBytes = QJsonDocument(QJsonObject{
            {"fam_tag", "7-Family FHK-10K Xenobrane"},
            {"mode", "Synthetic 8-Tap Cortical Test"},
            {"tap_labels", lblArr},
            {"domains", domArr},
            {"concepts", cArr},
        }).toJson(QJsonDocument::Compact);

        QFile f(packPath);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("XBRN", 4);
        const std::uint32_t hdr[7] = {1u, C, K, T, H, 1u, std::uint32_t(metaBytes.size())};
        f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));

        std::vector<std::int32_t> tapBlocks = {5, 11, 17, 23, 29, 35, 41, 47};
        std::vector<float> probeCos = {0.72f, 0.79f, 0.86f, 0.84f, 0.89f, 0.87f, 0.91f, 0.83f};
        f.write(reinterpret_cast<const char *>(tapBlocks.data()), qint64(tapBlocks.size() * sizeof(std::int32_t)));
        f.write(reinterpret_cast<const char *>(probeCos.data()), qint64(probeCos.size() * sizeof(float)));

        std::vector<float> lon(C), lat(C), canopy(C), uXeno(C * K);
        for (std::uint32_t i = 0; i < C; ++i) {
            lon[i] = -1.f + 2.f * (float((i * 2654435761u) & 0xFFFFu) / 65535.f);
            lat[i] = -0.95f + 1.90f * (float(((i * 40503u) >> 4) & 0xFFFFu) / 65535.f);
            canopy[i] = 0.25f + 0.75f * std::abs(std::sin(float(i) * 0.017f));
            float sq = 0.f;
            for (std::uint32_t k = 0; k < K; ++k) {
                const float v = std::sin(float(i * 13u + k * 29u) * 0.011f);
                uXeno[i * K + k] = v;
                sq += v * v;
            }
            const float inv = 1.f / std::max(1e-6f, std::sqrt(sq));
            for (std::uint32_t k = 0; k < K; ++k) uXeno[i * K + k] *= inv;
        }
        std::vector<float> muX(T * H, 0.f), wPk(T * H * K, 0.f), muT(T * K, 0.f);
        for (std::uint32_t d = 0; d < T; ++d) {
            for (std::uint32_t k = 0; k < K; ++k) {
                wPk[(d * H + (k % H)) * K + k] = 1.f;
            }
        }
        f.write(reinterpret_cast<const char *>(lon.data()), qint64(lon.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(lat.data()), qint64(lat.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(canopy.data()), qint64(canopy.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(uXeno.data()), qint64(uXeno.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(muX.data()), qint64(muX.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(wPk.data()), qint64(wPk.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(muT.data()), qint64(muT.size() * sizeof(float)));
        f.write(metaBytes);
        f.close();

        XenobraneFlightItem view;
        view.setSize(QSizeF(960, 540));
        view.setPackPath(packPath);
        QVERIFY(view.loaded());
        QCOMPARE(view.conceptCount(), 10000);
        QCOMPARE(view.numTaps(), 8);
        QCOMPARE(view.tapLabels(), labels);

        // Ingest 6 multi-depth steps including NaN/Inf resilience check
        std::vector<float> taps(T * H, 0.f);
        for (int s = 0; s < 6; ++s) {
            for (std::uint32_t d = 0; d < T; ++d) {
                for (std::uint32_t i = 0; i < H; ++i) {
                    taps[d * H + i] = std::cos(0.03f * float(i + s * 17 + d * 11));
                }
            }
            if (s == 2) {
                taps[0] = std::numeric_limits<float>::infinity();
                taps[1] = std::numeric_limits<float>::quiet_NaN();
            }
            view.ingestLiveTap(taps, int(T), int(H), 2000 + s, QString("w%1").arg(s), s, false, false);
        }
        QCOMPARE(view.tokenCount(), 6);
        QCOMPARE(view.topConcepts().size(), 10);

        // Live 10,000-concept search & ★ pin
        view.setSearchQuery("Quantum Chromo");
        QVERIFY(!view.searchResults().isEmpty());
        QCOMPARE(view.pinnedConceptId(), 4242);

        // Warm-up paint (one-time backdrop cache + font init), then benchmark steady-state 60 FPS budget
        QImage img(960, 540, QImage::Format_ARGB32_Premultiplied);
        {
            QPainter p(&img);
            view.paint(&p);
        }

        QElapsedTimer timer;
        timer.start();
        view.setDepthT(3.5);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        const qint64 adjMs = timer.elapsed();

        view.setFullStack(true);
        timer.restart();
        view.setDepthT(4.0);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        const qint64 fullMs = timer.elapsed();

        view.setWrapGlobe(true);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        qInfo("C=10000 8-tap steady-state timing: adjGhosts=%lld ms, fullStack8L=%lld ms", adjMs, fullMs);
        QVERIFY(!img.isNull());

        // Stress-test a 64-token streaming burst while reviewing an earlier token (!liveFollow)
        // to prove main-thread ingest never freezes UI during 70+ tok/s generation!
        view.jumpToToken(2);
        QVERIFY(!view.liveFollow());
        timer.restart();
        for (int s = 0; s < 64; ++s) {
            view.ingestLiveTap(taps, int(T), int(H), 3000 + s, QString("b%1").arg(s), 10 + s, false, false);
        }
        const qint64 burstMs = timer.elapsed();
        qInfo("C=10000 8-tap 64-token burst while reviewing earlier token: %lld ms (%.2f ms/tok)",
              burstMs, double(burstMs) / 64.0);
        QVERIFY(burstMs < 150);
    }

    void backendPrefersFhk10kPack() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        QDir().mkpath(dir.path() + "/results/xenobrane");
        const QStringList files = {
            "nemochonk-nano-95b-xenobrane.bin",
            "nemochonk-nano-95b-fhk-xenobrane.bin",
            "nemochonk-nano-95b-fhk-10k-xenobrane.bin",
        };
        for (const auto &fn : files) {
            QFile f(dir.path() + "/results/xenobrane/" + fn);
            QVERIFY(f.open(QIODevice::WriteOnly));
            f.write("XBRN", 4);
            f.close();
        }
        Backend b(dir.path());
        QCOMPARE(b.xenobranePacks().size(), 3);
        QVERIFY(b.xenobranePath().endsWith("nemochonk-nano-95b-fhk-10k-xenobrane.bin"));
        QVERIFY(b.xenobranePacks()[0].endsWith("nemochonk-nano-95b-fhk-10k-xenobrane.bin"));
        QVERIFY(b.xenobranePacks()[1].endsWith("nemochonk-nano-95b-fhk-xenobrane.bin"));
        QVERIFY(b.xenobranePacks()[2].endsWith("nemochonk-nano-95b-xenobrane.bin"));
    }

    void xenobraneSelfIePeakDecodeHttpContract() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        const QString packPath = dir.path() + "/selfie-test-xenobrane.bin";

        constexpr std::uint32_t C = 64;
        constexpr std::uint32_t K = 64;
        constexpr std::uint32_t T = 2;
        constexpr std::uint32_t H = 128;

        QJsonArray cArr;
        for (std::uint32_t i = 0; i < C; ++i) {
            cArr.push_back(QJsonObject{
                {"n", QString("Concept_%1").arg(i)},
                {"fn", QString("Concept_%1").arg(i)},
                {"d", "Philosophy"},
                {"x", 1},
            });
        }
        const QByteArray metaBytes = QJsonDocument(QJsonObject{
            {"fam_tag", "SelfIE Test Pack"},
            {"mode", "Unit Test"},
            {"tap_labels", QJsonArray{"D0·L9", "D1·L19"}},
            {"concepts", cArr},
        }).toJson(QJsonDocument::Compact);

        QFile f(packPath);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("XBRN", 4);
        const std::uint32_t hdr[7] = {1u, C, K, T, H, 1u, std::uint32_t(metaBytes.size())};
        f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        std::vector<std::int32_t> tapBlocks = {9, 19};
        std::vector<float> probeCos = {0.85f, 0.91f};
        f.write(reinterpret_cast<const char *>(tapBlocks.data()), qint64(tapBlocks.size() * sizeof(std::int32_t)));
        f.write(reinterpret_cast<const char *>(probeCos.data()), qint64(probeCos.size() * sizeof(float)));

        std::vector<float> lon(C, 0.f), lat(C, 0.f), canopy(C, 0.4f), uXeno(C * K, 0.f);
        for (std::uint32_t i = 0; i < C; ++i) {
            // Place concept 0 directly at map center (lon=0, lat=0) and spread others across the plane
            if (i == 0) {
                lon[i] = 0.0f;
                lat[i] = 0.0f;
            } else {
                lon[i] = -0.9f + 1.8f * float(i % 8) / 7.f;
                lat[i] = -0.8f + 1.6f * float(i / 8) / 7.f;
            }
            uXeno[i * K + (i % K)] = 1.0f;
        }
        std::vector<float> muX(T * H, 0.f), wPk(T * H * K, 0.f), muT(T * K, 0.f);
        for (std::uint32_t d = 0; d < T; ++d) {
            for (std::uint32_t k = 0; k < K; ++k) {
                wPk[(d * H + k) * K + k] = 1.0f;
            }
        }
        f.write(reinterpret_cast<const char *>(lon.data()), qint64(lon.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(lat.data()), qint64(lat.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(canopy.data()), qint64(canopy.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(uXeno.data()), qint64(uXeno.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(muX.data()), qint64(muX.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(wPk.data()), qint64(wPk.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(muT.data()), qint64(muT.size() * sizeof(float)));
        f.write(metaBytes);
        f.close();

        // Start a localhost HTTP mock for POST /v1/xenobrane/decode_peak
        QTcpServer srv;
        QVERIFY(srv.listen(QHostAddress::LocalHost, 0));
        int requestCount = 0;
        int lastVecBytes = 0;
        int lastSourceBlock = -1;
        QObject::connect(&srv, &QTcpServer::newConnection, &srv, [&]() {
            while (QTcpSocket *sock = srv.nextPendingConnection()) {
                auto buf = std::make_shared<QByteArray>();
                QObject::connect(sock, &QTcpSocket::readyRead, sock, [sock, buf, &requestCount, &lastVecBytes, &lastSourceBlock]() {
                    buf->append(sock->readAll());
                    const int hdrEnd = buf->indexOf("\r\n\r\n");
                    if (hdrEnd < 0) return;
                    const QByteArray hdrs = buf->left(hdrEnd);
                    int contentLen = 0;
                    for (const QByteArray &line : hdrs.split('\n')) {
                        if (line.toLower().startsWith("content-length:")) {
                            contentLen = line.mid(15).trimmed().toInt();
                        }
                    }
                    if (buf->size() < hdrEnd + 4 + contentLen) return;
                    const QByteArray body = buf->mid(hdrEnd + 4, contentLen);
                    const QJsonObject reqObj = QJsonDocument::fromJson(body).object();
                    const QByteArray rawF16 = QByteArray::fromBase64(reqObj.value("vec_f16_b64").toString().toLatin1());
                    ++requestCount;
                    lastVecBytes = rawF16.size();
                    lastSourceBlock = reqObj.value("source_block").toInt(-1);

                    const QByteArray respBody = QJsonDocument(QJsonObject{
                        {"ok", true},
                        {"concept", "Disclaiming subjective consciousness"},
                        {"raw", "Disclaiming subjective consciousness"},
                        {"prefill_ms", 18.0},
                        {"decode_ms", 92.0},
                        {"reused_prefix", true},
                    }).toJson(QJsonDocument::Compact);
                    const QByteArray http =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                        QByteArray::number(respBody.size()) + "\r\nConnection: close\r\n\r\n" + respBody;
                    sock->write(http);
                    sock->flush();
                    sock->disconnectFromHost();
                    sock->deleteLater();
                });
            }
        });

        XenobraneFlightItem view;
        view.setSize(QSizeF(800, 480));
        view.setPackPath(packPath);
        view.setDecodeEndpoint(QString("http://127.0.0.1:%1/v1/xenobrane/decode_peak").arg(srv.serverPort()));
        QVERIFY(view.selfIeEnabled());

        // Inject a strong activation right on Concept_0 (lon=0, lat=0) so center of brane is a 100% peak!
        std::vector<float> taps(T * H, 0.f);
        for (std::uint32_t d = 0; d < T; ++d) {
            taps[d * H + 0] = 1.0f;
            taps[d * H + 65] = 0.25f;  // extra non-64-D component preserved in rawH16!
        }
        view.ingestLiveTap(taps, int(T), int(H), 42, "conscious", 1, false, false);

        // Paint once to populate pick buffer
        QImage img(800, 480, QImage::Format_ARGB32_Premultiplied);
        {
            QPainter p(&img);
            view.paint(&p);
        }

        // Hover over the center peak (lon=0, lat=0) and wait for 140 ms dwell + localhost HTTP reply
        QHoverEvent hev(QEvent::HoverMove, QPointF(400.0, 265.0), QPointF(400.0, 265.0), QPointF(399.0, 265.0));
        QCoreApplication::sendEvent(&view, &hev);
        QTRY_VERIFY_WITH_TIMEOUT(requestCount == 1, 2000);
        QCOMPARE(lastVecBytes, int(H * sizeof(std::uint16_t)));
        QCOMPARE(lastSourceBlock, 19);
        QTRY_VERIFY_WITH_TIMEOUT(view.hoverText().contains("SelfIE: Disclaiming subjective consciousness"), 2000);

        // Paint the upgraded SelfIE Focus Inspector Card cleanly
        {
            QPainter p(&img);
            view.paint(&p);
        }
        QVERIFY(!img.isNull());

        // Jitter mouse 1 px on the same peak -> must hit cache (zero extra HTTP requests!)
        QHoverEvent hev2(QEvent::HoverMove, QPointF(401.0, 265.0), QPointF(401.0, 265.0), QPointF(400.0, 265.0));
        QCoreApplication::sendEvent(&view, &hev2);
        QTest::qWait(220);
        QCOMPARE(requestCount, 1);
    }

    void xenobraneSculptLockAndBranchHttpContract() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        const QString packPath = dir.path() + "/sculpt-test-xenobrane.bin";

        constexpr std::uint32_t C = 64;
        constexpr std::uint32_t K = 64;
        constexpr std::uint32_t T = 2;
        constexpr std::uint32_t H = 128;

        QJsonArray cArr;
        for (std::uint32_t i = 0; i < C; ++i) {
            cArr.push_back(QJsonObject{
                {"n", QString("Concept_%1").arg(i)},
                {"fn", QString("Concept_%1").arg(i)},
                {"d", "Physics"},
                {"x", 1},
            });
        }
        const QByteArray metaBytes = QJsonDocument(QJsonObject{
            {"fam_tag", "Sculpt Test Pack"},
            {"mode", "Unit Test"},
            {"tap_labels", QJsonArray{"D0·L9", "D1·L19"}},
            {"concepts", cArr},
        }).toJson(QJsonDocument::Compact);

        QFile f(packPath);
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("XBRN", 4);
        const std::uint32_t hdr[7] = {1u, C, K, T, H, 1u, std::uint32_t(metaBytes.size())};
        f.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        std::vector<std::int32_t> tapBlocks = {9, 19};
        std::vector<float> probeCos = {0.85f, 0.91f};
        f.write(reinterpret_cast<const char *>(tapBlocks.data()), qint64(tapBlocks.size() * sizeof(std::int32_t)));
        f.write(reinterpret_cast<const char *>(probeCos.data()), qint64(probeCos.size() * sizeof(float)));

        std::vector<float> lon(C, 0.f), lat(C, 0.f), canopy(C, 0.4f), uXeno(C * K, 0.f);
        for (std::uint32_t i = 0; i < C; ++i) {
            lon[i] = -0.9f + 1.8f * float(i % 8) / 7.f;
            lat[i] = -0.8f + 1.6f * float(i / 8) / 7.f;
            uXeno[i * K + (i % K)] = 1.0f;
        }
        std::vector<float> muX(T * H, 0.f), wPk(T * H * K, 0.f), muT(T * K, 0.f);
        for (std::uint32_t d = 0; d < T; ++d) {
            for (std::uint32_t k = 0; k < K; ++k) {
                wPk[(d * H + k) * K + k] = 1.0f;
            }
        }
        f.write(reinterpret_cast<const char *>(lon.data()), qint64(lon.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(lat.data()), qint64(lat.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(canopy.data()), qint64(canopy.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(uXeno.data()), qint64(uXeno.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(muX.data()), qint64(muX.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(wPk.data()), qint64(wPk.size() * sizeof(float)));
        f.write(reinterpret_cast<const char *>(muT.data()), qint64(muT.size() * sizeof(float)));
        f.write(metaBytes);
        f.close();

        // Localhost HTTP mock handling /v1/xenobrane/extract, /v1/xenobrane/sculpt_locks, and /v1/xenobrane/branch_steer
        QTcpServer srv;
        QVERIFY(srv.listen(QHostAddress::LocalHost, 0));
        int extractCalls = 0;
        int lockCalls = 0;
        int lastLockPinCount = -1;
        bool lastLockCleared = false;
        int branchCalls = 0;
        int lastBranchPos = -1;
        int lastBranchPinCount = -1;
        QString lastBranchMode;

        QObject::connect(&srv, &QTcpServer::newConnection, &srv, [&]() {
            while (QTcpSocket *sock = srv.nextPendingConnection()) {
                auto buf = std::make_shared<QByteArray>();
                QObject::connect(sock, &QTcpSocket::readyRead, sock, [&, sock, buf]() {
                    buf->append(sock->readAll());
                    const int hdrEnd = buf->indexOf("\r\n\r\n");
                    if (hdrEnd < 0) return;
                    const QByteArray hdrs = buf->left(hdrEnd);
                    const QByteArray firstLine = hdrs.left(hdrs.indexOf("\r\n"));
                    int contentLen = 0;
                    for (const QByteArray &line : hdrs.split('\n')) {
                        if (line.toLower().startsWith("content-length:")) {
                            contentLen = line.mid(15).trimmed().toInt();
                        }
                    }
                    if (buf->size() < hdrEnd + 4 + contentLen) return;
                    const QByteArray body = buf->mid(hdrEnd + 4, contentLen);
                    const QJsonObject reqObj = QJsonDocument::fromJson(body).object();

                    QByteArray respBody;
                    if (firstLine.contains("/v1/xenobrane/extract")) {
                        ++extractCalls;
                        // Return IEEE-754 FP16 vector pointing purely along Concept_3 (0x3C00 = 1.0f16)
                        QByteArray raw(int(H * sizeof(std::uint16_t)), '\0');
                        auto *u16 = reinterpret_cast<std::uint16_t *>(raw.data());
                        u16[3] = 0x3C00u;
                        respBody = QJsonDocument(QJsonObject{
                            {"count", 1},
                            {"num_taps", 1},
                            {"hidden_dim", int(H)},
                            {"taps_f16_b64", QString::fromLatin1(raw.toBase64())},
                        }).toJson(QJsonDocument::Compact);
                    } else if (firstLine.contains("/v1/xenobrane/sculpt_locks")) {
                        ++lockCalls;
                        lastLockCleared = reqObj.value("clear").toBool(false);
                        lastLockPinCount = reqObj.value("pins").toArray().size();
                        respBody = QJsonDocument(QJsonObject{
                            {"ok", true},
                            {"count", lastLockCleared ? 0 : lastLockPinCount},
                            {"apply_ms", 0.4},
                        }).toJson(QJsonDocument::Compact);
                    } else if (firstLine.contains("/v1/xenobrane/branch_steer")) {
                        ++branchCalls;
                        lastBranchPos = reqObj.value("branch_at_pos").toInt(-1);
                        lastBranchMode = reqObj.value("mode").toString();
                        lastBranchPinCount = reqObj.value("pins").toArray().size();
                        respBody = QJsonDocument(QJsonObject{
                            {"ok", true},
                            {"branch_at_pos", lastBranchPos},
                            {"generated_tokens", 12},
                            {"decode_tps", 68.5},
                        }).toJson(QJsonDocument::Compact);
                    }
                    const QByteArray http =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                        QByteArray::number(respBody.size()) + "\r\nConnection: close\r\n\r\n" + respBody;
                    sock->write(http);
                    sock->flush();
                    sock->disconnectFromHost();
                    sock->deleteLater();
                });
            }
        });

        XenobraneFlightItem view;
        view.setSize(QSizeF(800, 480));
        view.setPackPath(packPath);
        view.setApiBaseUrl(QString("http://127.0.0.1:%1").arg(srv.serverPort()));

        // Seed 4-token trajectory at pos = 10, 11, 12, 13
        std::vector<float> taps(T * H, 0.f);
        for (int s = 0; s < 4; ++s) {
            std::fill(taps.begin(), taps.end(), 0.f);
            for (std::uint32_t d = 0; d < T; ++d) taps[d * H + std::size_t(s)] = 1.0f;
            view.ingestLiveTap(taps, int(T), int(H), 100 + s, QString("tok%1").arg(s), 10 + s, false, false);
        }
        QCOMPARE(view.tokenCount(), 4);

        // 1. Free-form concept extraction -> Top-N matches + automatic 3D sculpt handle!
        view.extractConceptQuery("thermodynamics");
        QTRY_VERIFY_WITH_TIMEOUT(extractCalls == 1 && !view.extractBusy(), 2000);
        QVERIFY(view.extractedMatches().size() >= 2);
        QCOMPARE(view.extractedMatches()[1].toMap().value("id").toInt(), 3);
        QCOMPARE(view.sculptPins().size(), 1);

        // 2. Add a second negative ablation pin from 10K concept #5 and LOCK it globally
        view.addSculptPinFromConcept(5, -1.2);
        QCOMPARE(view.sculptPins().size(), 2);
        const QString ablateId = view.sculptPins()[1].toMap().value("id").toString();
        view.toggleSculptPinLock(ablateId);
        QCOMPARE(view.lockedPinCount(), 1);
        QTRY_VERIFY_WITH_TIMEOUT(lockCalls == 1 && lastLockPinCount == 1 && !lastLockCleared, 2000);

        // 3. Pause at token index 2 (pos=12) and run counterfactual branch-steer!
        view.jumpToToken(2);
        view.setSculptMode("sustained");
        view.runBranchFromCurrentToken();
        QVERIFY(view.hasGhostFork());
        QCOMPARE(view.tokenCount(), 3);
        QTRY_VERIFY_WITH_TIMEOUT(branchCalls == 1 && !view.branchBusy(), 2000);
        QCOMPARE(lastBranchPos, 12);
        QCOMPARE(lastBranchMode, QString("sustained"));
        // Only the 1 UNLOCKED pin is sent in branch_steer.pins (locked pin is already in server base_specs!)
        QCOMPARE(lastBranchPinCount, 1);

        // 4. Incoming branched ITAP tokens at pos=13, 14 append cleanly without clearing ghost fork!
        std::fill(taps.begin(), taps.end(), 0.f);
        for (std::uint32_t d = 0; d < T; ++d) taps[d * H + 3] = 1.0f;
        view.ingestLiveTap(taps, int(T), int(H), 201, "heat", 13, false, false);
        view.ingestLiveTap(taps, int(T), int(H), 202, "engine", 14, false, false);
        QCOMPARE(view.tokenCount(), 5);
        QVERIFY(view.hasGhostFork());

        // Paint Ghost Fork Ribbon + 3D Sculpt Handles cleanly
        QImage img(800, 480, QImage::Format_ARGB32_Premultiplied);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        QVERIFY(!img.isNull());

        // 5. Clearing pins clears global server locks cleanly
        view.clearSculptPins();
        QCOMPARE(view.sculptPins().size(), 0);
        QCOMPARE(view.lockedPinCount(), 0);
        QTRY_VERIFY_WITH_TIMEOUT(lockCalls == 2 && lastLockCleared, 2000);
    }
};

QTEST_MAIN(LeChatonTests)
#include "lechaton_tests.moc"
