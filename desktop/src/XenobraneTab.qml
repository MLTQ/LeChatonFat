import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import LeChaton 1.0

// Live Xenobrane Activation Flight Monitor:
// Real-time 4-depth cortical fMRI terrain (D0=L9 -> D1=L19 -> D2=L29 -> D3=L39) projected via
// closed-form Plato's Key W_PK into the frozen 6-Family Frontier Xenobrane (1,000 concepts x 64-D),
// with Flat Map <-> 3D Planet morph, Gold Token Flight Ribbon, Violet D0->D3 Orbit Spiral,
// and Top-10 Live Neuralese Mind Reader.
Item {
    id: root

    property var tapScopeRef: null
    property string packPath: ""
    property color accentColor: "#cf3c4e"
    property color accentFg: "#fff5f5"
    property color panelBg: "#1a0d11"
    property color cellBg: "#13090c"
    property color borderCol: "#351b22"
    property color textPrimary: "#f5eceb"
    property color textMuted: "#a3828a"
    property int cornerRadius: 5

    readonly property bool hasFieldFocus: false
    readonly property int tokenCount: flight.tokenCount
    readonly property bool loaded: flight.loaded
    readonly property bool isLiveFit: flight.isLiveFit

    function reloadPack() {
        flight.reloadPack();
    }

    component XenoPill: Rectangle {
        property string text: ""
        property bool active: false
        property bool pillEnabled: true
        property color activeColor: root.accentColor
        property string tip: ""
        signal clicked()

        height: 24
        implicitWidth: xpLbl.implicitWidth + 12
        radius: Math.min(4, root.cornerRadius)
        opacity: pillEnabled ? 1.0 : 0.42
        color: active
            ? Qt.rgba(Qt.color(activeColor).r, Qt.color(activeColor).g, Qt.color(activeColor).b, 0.24)
            : "#1a0c10"
        border.width: 1
        border.color: active ? activeColor : "#3d1f27"

        Text {
            id: xpLbl
            anchors.centerIn: parent
            text: parent.text
            font.family: "monospace"
            font.pixelSize: 9
            font.bold: parent.active
            color: parent.active ? "#fff5f5" : "#c7a6ad"
        }
        MouseArea {
            id: xpMa
            anchors.fill: parent
            hoverEnabled: true
            enabled: parent.pillEnabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: parent.clicked()
        }
        ToolTip.visible: xpMa.containsMouse && tip.length > 0
        ToolTip.text: tip
    }

    Connections {
        target: backend
        function onXenobranePackRebuilt() {
            flight.reloadPack();
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Left / Center: Full-Bleed Xenobrane Activation Flight Viewport + Bottom Flight Deck ──
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // 3D/2D fMRI Terrain Viewport
            Item {
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true

                XenobraneFlight {
                    id: flight
                    anchors.fill: parent
                    source: root.tapScopeRef
                    packPath: root.packPath
                    accentColor: root.accentColor
                }

                // Floating Top Control & Camera Strip
                Rectangle {
                    id: topHud
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.margins: 8
                    height: topHudFlow.implicitHeight + 10
                    radius: root.cornerRadius
                    color: Qt.rgba(22 / 255, 10 / 255, 14 / 255, 0.90)
                    border.width: 1
                    border.color: "#3d1f27"

                    Flow {
                        id: topHudFlow
                        anchors.fill: parent
                        anchors.margins: 5
                        spacing: 6

                        // Flat Map <-> 3D Planet Morph Button
                        Rectangle {
                            height: 24
                            width: morphLbl.implicitWidth + 16
                            radius: Math.min(4, root.cornerRadius)
                            gradient: Gradient {
                                orientation: Gradient.Horizontal
                                GradientStop { position: 0.0; color: flight.wrapGlobe ? "#cf3c4e" : "#291219" }
                                GradientStop { position: 1.0; color: flight.wrapGlobe ? "#e4b267" : "#3a1922" }
                            }
                            border.width: 1
                            border.color: flight.wrapGlobe ? "#f2c57c" : "#5c2b37"
                            Text {
                                id: morphLbl
                                anchors.centerIn: parent
                                text: flight.wrapGlobe ? "◉ 3D PLANET  ⇄  FLAT" : "⊞ FLAT MAP  ⇄  3D PLANET"
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                                color: flight.wrapGlobe ? "#140609" : "#f5eceb"
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: flight.toggleWrapGlobe()
                            }
                        }

                        Rectangle { width: 1; height: 22; color: "#3d1f27" }

                        XenoPill { text: "3D PANORAMIC"; onClicked: flight.setCameraPreset("panoramic") }
                        XenoPill { text: "2D TOP-DOWN";  onClicked: flight.setCameraPreset("top") }
                        XenoPill { text: "HORIZON";      onClicked: flight.setCameraPreset("horizon") }

                        Rectangle { width: 1; height: 22; color: "#3d1f27" }

                        // Plato's Key Calibration Status Badge + Live Fit Trigger
                        Rectangle {
                            height: 24
                            width: pkBadgeTxt.implicitWidth + 14
                            radius: Math.min(4, root.cornerRadius)
                            color: flight.isLiveFit ? "#14261c" : "#2b1615"
                            border.width: 1
                            border.color: flight.isLiveFit ? "#22c55e" : "#d49a4c"
                            Text {
                                id: pkBadgeTxt
                                anchors.centerIn: parent
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                                color: flight.isLiveFit ? "#86efac" : "#f5d08e"
                                text: flight.loaded
                                    ? (flight.isLiveFit
                                        ? ("LIVE PLATO'S KEY · " + flight.probeCosSummary)
                                        : ("BOOTSTRAP · " + flight.probeCosSummary))
                                    : "NO PACK"
                            }
                        }

                        XenoPill {
                            text: backend.xenobraneFitBusy ? "CALIBRATING…" : "FIT LIVE PLATO'S KEY"
                            active: backend.xenobraneFitBusy || !flight.isLiveFit
                            activeColor: "#e4b267"
                            pillEnabled: backend.healthy && !backend.xenobraneFitBusy
                            tip: qsTr("Extract live 4-depth NemoChonk residuals across 250 Xenobrane concepts and solve closed-form W_PK")
                            onClicked: backend.fitXenobraneLive(250)
                        }
                    }
                }

                // Live Flight Title Pill (under top bar)
                Rectangle {
                    anchors.top: topHud.bottom
                    anchors.left: parent.left
                    anchors.topMargin: 6
                    anchors.leftMargin: 8
                    height: 22
                    width: Math.min(parent.width - 24, hudTitleTxt.implicitWidth + 16)
                    radius: 4
                    color: Qt.rgba(20 / 255, 9 / 255, 13 / 255, 0.84)
                    border.width: 1
                    border.color: "#381c23"

                    Text {
                        id: hudTitleTxt
                        anchors.centerIn: parent
                        width: parent.width - 12
                        elide: Text.ElideRight
                        font.family: "monospace"
                        font.pixelSize: 9
                        color: "#ebd8db"
                        text: backend.xenobraneFitBusy
                            ? ("Calibrating: " + backend.xenobraneFitStatus)
                            : flight.hudTitle
                    }
                }

                // Bottom-Left Floating Xenobrane Legend Card
                Rectangle {
                    anchors.left: parent.left
                    anchors.bottom: parent.bottom
                    anchors.margins: 8
                    width: legendCol.implicitWidth + 16
                    height: legendCol.implicitHeight + 12
                    radius: root.cornerRadius
                    color: Qt.rgba(20 / 255, 9 / 255, 13 / 255, 0.86)
                    border.width: 1
                    border.color: "#381c23"

                    ColumnLayout {
                        id: legendCol
                        anchors.centerIn: parent
                        spacing: 3

                        RowLayout {
                            spacing: 6
                            Rectangle {
                                width: 18; height: 6; radius: 2
                                gradient: Gradient {
                                    orientation: Gradient.Horizontal
                                    GradientStop { position: 0.0; color: "#5c1121" }
                                    GradientStop { position: 0.45; color: "#c2243d" }
                                    GradientStop { position: 0.78; color: "#f08a38" }
                                    GradientStop { position: 1.0; color: "#ffe59e" }
                                }
                            }
                            Text { text: "Live Cortical fMRI Resonance"; font.family: "monospace"; font.pixelSize: 8; color: "#ebd8db" }
                        }
                        RowLayout {
                            spacing: 6
                            Rectangle { width: 18; height: 2; color: "#e8b882" }
                            Text { text: "6-Family Xenobrane Continents"; font.family: "monospace"; font.pixelSize: 8; color: "#c7a6ad" }
                        }
                        RowLayout {
                            spacing: 6
                            Rectangle { width: 18; height: 2; color: "#f5c85b" }
                            Text { text: "Gold Ribbon · Token Flight"; font.family: "monospace"; font.pixelSize: 8; color: "#f5d08e" }
                        }
                        RowLayout {
                            spacing: 6
                            Rectangle { width: 18; height: 2; color: "#e879a8" }
                            Text { text: "Rose Spiral · D0→D3 Orbit"; font.family: "monospace"; font.pixelSize: 8; color: "#f5b8d0" }
                        }
                    }
                }

                // Bottom-Right Floating Hover Concept Callout Pill
                Rectangle {
                    visible: flight.hoverText.length > 0
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 8
                    height: 24
                    width: Math.min(parent.width - 240, hovTxt.implicitWidth + 16)
                    radius: 4
                    color: Qt.rgba(24 / 255, 10 / 255, 14 / 255, 0.94)
                    border.width: 1
                    border.color: "#e4b267"
                    Text {
                        id: hovTxt
                        anchors.centerIn: parent
                        text: flight.hoverText
                        font.family: "monospace"
                        font.pixelSize: 9
                        font.bold: true
                        color: "#fce8b8"
                    }
                }
            }

            // ── Bottom Interactive Token Ribbon & Flight Playback Deck ───────────────────────────
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 68
                color: "#13090c"
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: "#351b22" }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    anchors.topMargin: 5
                    anchors.bottomMargin: 5
                    spacing: 4

                    // Interactive Clickable Token Flight Ribbon
                    ListView {
                        id: tokenRibbon
                        Layout.fillWidth: true
                        Layout.preferredHeight: 22
                        orientation: ListView.Horizontal
                        clip: true
                        spacing: 3
                        model: flight.flightTokens

                        onCountChanged: {
                            if (flight.liveFollow && count > 0) {
                                positionViewAtEnd();
                            }
                        }

                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool isCur: Math.round(flight.playT) === modelData.idx
                            height: 20
                            width: Math.max(20, tChipLbl.implicitWidth + 10)
                            radius: 3
                            color: isCur
                                ? "#e4b267"
                                : (modelData.thinking
                                    ? Qt.rgba(232 / 255, 121 / 255, 168 / 255, 0.16)
                                    : Qt.rgba(207 / 255, 60 / 255, 78 / 255, 0.16))
                            border.width: 1
                            border.color: isCur
                                ? "#fff5f5"
                                : (modelData.thinking ? "#c9628b" : "#5e2531")

                            Text {
                                id: tChipLbl
                                anchors.centerIn: parent
                                text: modelData.tok
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: isCur
                                color: isCur ? "#140609" : (modelData.thinking ? "#f7cfe0" : "#f5eceb")
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: flight.jumpToToken(modelData.idx)
                            }
                        }

                        Text {
                            anchors.centerIn: parent
                            visible: flight.tokenCount === 0
                            text: qsTr("Live token flight ribbon — send any prompt to watch NemoChonk fly across the 6-Family Xenobrane in real time")
                            font.family: "monospace"
                            font.pixelSize: 9
                            color: "#7d5a62"
                        }
                    }

                    // Playback Controls + Scrubber
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        XenoPill {
                            text: flight.playingFlight ? "❚❚ PAUSE" : "▶ PLAY FLIGHT"
                            active: flight.playingFlight
                            activeColor: "#e4b267"
                            pillEnabled: flight.tokenCount > 1
                            onClicked: flight.togglePlayFlight()
                        }
                        XenoPill {
                            text: flight.playingOrbit ? "❚❚ ORBIT" : "◉ ORBIT D0→D3"
                            active: flight.playingOrbit
                            activeColor: "#e879a8"
                            pillEnabled: flight.tokenCount > 0
                            onClicked: flight.togglePlayOrbit()
                        }
                        XenoPill {
                            text: "● LIVE"
                            active: flight.liveFollow
                            activeColor: "#4ade80"
                            tip: qsTr("Automatically lock to newest incoming ITAP token")
                            onClicked: flight.liveFollow = !flight.liveFollow
                        }

                        Slider {
                            Layout.fillWidth: true
                            from: 0
                            to: Math.max(1, flight.tokenCount - 1)
                            value: flight.playT
                            enabled: flight.tokenCount > 1
                            onMoved: {
                                flight.liveFollow = false;
                                flight.playT = value;
                            }
                        }

                        Text {
                            text: flight.stepLabel
                            font.family: "monospace"
                            font.pixelSize: 9
                            font.bold: true
                            color: "#f2c57c"
                        }

                        XenoPill {
                            text: "CLR"
                            pillEnabled: flight.tokenCount > 0
                            onClicked: flight.clearFlight()
                        }
                    }
                }
            }
        }

        // ── Right 308px Side Rail: Depth/Optics + Top-10 Live Neuralese Mind Reader ──────────────
        Rectangle {
            Layout.preferredWidth: 308
            Layout.fillHeight: true
            color: "#150a0d"
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: "#351b22" }

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 8

                // Card 1: Depth, Context & fMRI Optics
                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: opticsCol.implicitHeight + 16
                    radius: root.cornerRadius
                    color: "#1c0e12"
                    border.width: 1
                    border.color: "#3a1d25"

                    ColumnLayout {
                        id: opticsCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 8
                        spacing: 5

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                text: "DEPTH · CONTEXT · OPTICS"
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                                color: "#f2c57c"
                            }
                            Text {
                                Layout.fillWidth: true
                                horizontalAlignment: Text.AlignRight
                                elide: Text.ElideRight
                                text: flight.famTag
                                font.family: "monospace"
                                font.pixelSize: 8
                                color: "#9c7880"
                            }
                        }

                        // Depth D0..D3 (L9 -> L19 -> L29 -> L39)
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "DEPTH"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 48 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.0; to: 3.0; stepSize: 0.05
                                value: flight.depthT
                                onMoved: flight.depthT = value
                            }
                            Text {
                                readonly property var blkNames: ["L9", "L19", "L29", "L39"]
                                text: "D" + flight.depthT.toFixed(1) + " " + blkNames[Math.min(3, Math.round(flight.depthT))]
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#f5b8d0"
                                Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Context EMA
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "CTX EMA"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 48 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.0; to: 0.85; stepSize: 0.05
                                value: flight.emaBeta
                                onMoved: flight.emaBeta = value
                            }
                            Text {
                                text: flight.emaBeta.toFixed(2)
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Flight Speed
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "SPEED"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 48 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.2; to: 3.5; stepSize: 0.1
                                value: flight.flightSpeed
                                onMoved: flight.flightSpeed = value
                            }
                            Text {
                                text: flight.flightSpeed.toFixed(1) + "×"
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // fMRI Sharpness
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "SHARP"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 48 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 3.0; to: 24.0; stepSize: 0.5
                                value: flight.fmriSharpness
                                onMoved: flight.fmriSharpness = value
                            }
                            Text {
                                text: flight.fmriSharpness.toFixed(1) + "°"
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Wireframe Boldness
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "WIRE"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 48 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.3; to: 3.5; stepSize: 0.1
                                value: flight.wireBoldness
                                onMoved: flight.wireBoldness = value
                            }
                            Text {
                                text: flight.wireBoldness.toFixed(1) + "×"
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Compact overlay toggle pills
                        Flow {
                            Layout.fillWidth: true
                            spacing: 4
                            XenoPill { text: "RIBBON"; active: flight.showRibbon; activeColor: "#e4b267"; onClicked: flight.showRibbon = !flight.showRibbon }
                            XenoPill { text: "ORBIT";  active: flight.showOrbit;  activeColor: "#e879a8"; onClicked: flight.showOrbit = !flight.showOrbit }
                            XenoPill { text: "WIRE";   active: flight.showWire;   activeColor: "#cf3c4e"; onClicked: flight.showWire = !flight.showWire }
                            XenoPill { text: "SPIN";   active: flight.autoSpin;   activeColor: "#4ade80"; onClicked: flight.autoSpin = !flight.autoSpin }
                            XenoPill { text: "LOOP";   active: flight.loopPlayback; activeColor: "#c7a6ad"; onClicked: flight.loopPlayback = !flight.loopPlayback }
                        }
                    }
                }

                // Card 2: Live Neuralese Mind Reader (Top-10 Resonating Concepts in 64-D Xenobrane)
                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    radius: root.cornerRadius
                    color: "#1c0e12"
                    border.width: 1
                    border.color: "#3a1d25"
                    clip: true

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 6

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: "LIVE NEURALESE MIND READER"
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                                color: "#eb7a8d"
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: "TOP 10 · 64-D"
                                font.family: "monospace"
                                font.pixelSize: 8
                                color: "#9c7880"
                            }
                        }

                        ListView {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            spacing: 5
                            model: flight.topConcepts

                            delegate: Item {
                                required property var modelData
                                width: ListView.view.width
                                height: 28

                                readonly property color barCol: modelData.rank <= 3 ? "#e85d75"
                                                              : (modelData.rank <= 6 ? "#e4b267" : "#b86b7a")

                                ColumnLayout {
                                    anchors.fill: parent
                                    spacing: 2

                                    RowLayout {
                                        Layout.fillWidth: true
                                        spacing: 5
                                        Text {
                                            text: (modelData.rank < 10 ? "0" : "") + modelData.rank
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: barCol
                                        }
                                        Text {
                                            Layout.fillWidth: true
                                            text: modelData.name
                                            font.family: "monospace"
                                            font.pixelSize: 10
                                            font.bold: modelData.rank <= 3
                                            color: modelData.rank <= 3 ? "#fff5f5" : "#e5cfd2"
                                            elide: Text.ElideRight
                                        }
                                        Text {
                                            text: Number(modelData.cos).toFixed(3)
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            color: barCol
                                        }
                                    }

                                    // Resonance bar
                                    Rectangle {
                                        Layout.fillWidth: true
                                        height: 5
                                        radius: 2
                                        color: "#2b141a"

                                        Rectangle {
                                            height: parent.height
                                            radius: 2
                                            width: Math.max(4, parent.width * Math.min(1.0, Math.max(0.0, Number(modelData.pct))))
                                            color: barCol
                                            Behavior on width { NumberAnimation { duration: 90 } }
                                        }
                                    }
                                }
                            }

                            Text {
                                anchors.centerIn: parent
                                width: parent.width - 16
                                visible: flight.topConcepts.length === 0
                                horizontalAlignment: Text.AlignHCenter
                                wrapMode: Text.Wrap
                                font.family: "monospace"
                                font.pixelSize: 9
                                color: "#7d5a62"
                                text: qsTr("Waiting for NemoChonk ITAP stream…\nTop-10 resonating 6-Family Xenobrane concepts will appear live here.")
                            }
                        }

                        Text {
                            Layout.fillWidth: true
                            text: flight.statusText
                            font.family: "monospace"
                            font.pixelSize: 8
                            color: "#9c7880"
                            elide: Text.ElideRight
                        }
                    }
                }
            }
        }
    }
}
