import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import LeChaton 1.0

// Live 3D Xenobrane Cortical Brane Stack & Activation Flight Monitor:
// Model-agnostic, arbitrary-depth (1..16 layers) and C = 1,000..10,000+ concepts projected via
// closed-form Plato's Key W_PK into the frozen Xenobrane manifold (64-D), featuring:
//   - Far-Left Vertical Cortical Scrubber Rail with live moving L-1 (coral) & L+1 (cyan) Ghost Branes
//   - Full Cortical Stack toggle & Flat Brane <-> 3D Planet Concentric Shells morph
//   - 3D Vertical Depth-Evolution Pillar + Gold Token Flight Ribbon + 20-Domain Continent Labels
//   - Live Pack Selector ComboBox, 10,000-Concept Search + ★ Beacon, and Top-10 Neuralese Mind Reader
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

    readonly property bool hasFieldFocus: searchField.activeFocus
    readonly property int tokenCount: flight.tokenCount
    readonly property bool loaded: flight.loaded
    readonly property bool isLiveFit: flight.isLiveFit

    function reloadPack() {
        flight.reloadPack();
    }

    function formatCount(n) {
        return String(Math.max(0, Math.round(n))).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    }

    function shortPackName(path) {
        if (!path || path.length === 0) return "No Pack";
        var file = path.split("/").pop();
        var lower = file.toLowerCase();
        if (lower.indexOf("fhk-10k") >= 0 || lower.indexOf("fhk_10k") >= 0 || lower.indexOf("fhk-10000") >= 0) {
            return "FHK-10K";
        }
        if (lower.indexOf("fhk") >= 0) {
            return "FHK-1K";
        }
        if (lower.indexOf("xenobrane") >= 0) {
            return "Xeno-1K";
        }
        return file.replace(/\.bin$/i, "").slice(0, 18);
    }

    function fullPackLabel(path) {
        if (!path || path.length === 0) return "No Pack";
        var file = path.split("/").pop();
        return shortPackName(path) + " · " + file;
    }

    function layerLabelAt(idx) {
        var lbls = flight.tapLabels;
        if (lbls && lbls.length > 0) {
            var ci = Math.min(lbls.length - 1, Math.max(0, idx));
            return lbls[ci];
        }
        return "D" + Math.max(0, idx);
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

    // Keyboard layer scrolling when viewing Xenobrane tab (disabled while typing in search)
    Shortcut {
        sequence: "Up"
        enabled: root.visible && !root.hasFieldFocus && flight.numTaps > 1
        onActivated: flight.stepDepth(0.5)
    }
    Shortcut {
        sequence: "Down"
        enabled: root.visible && !root.hasFieldFocus && flight.numTaps > 1
        onActivated: flight.stepDepth(-0.5)
    }
    Shortcut {
        sequence: "]"
        enabled: root.visible && !root.hasFieldFocus && flight.numTaps > 1
        onActivated: flight.stepDepth(1.0)
    }
    Shortcut {
        sequence: "["
        enabled: root.visible && !root.hasFieldFocus && flight.numTaps > 1
        onActivated: flight.stepDepth(-1.0)
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Left / Center: Vertical Cortical Rail + 3D Brane Stack Viewport + Bottom Flight Deck ──
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            RowLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 0

                // ── Far-Left Vertical Cortical Layer Scrubber Rail (width: 92) ───────────────────
                Rectangle {
                    Layout.preferredWidth: 92
                    Layout.fillHeight: true
                    color: "#14090c"

                    WheelHandler {
                        enabled: flight.numTaps > 1
                        onWheel: function(ev) {
                            var dy = ev.angleDelta.y;
                            if (Math.abs(dy) > 0) {
                                flight.stepDepth((dy / 120.0) * 0.40);
                            }
                        }
                    }

                    Rectangle {
                        anchors.right: parent.right
                        width: 1
                        height: parent.height
                        color: "#351b22"
                    }

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 5
                        anchors.rightMargin: 6
                        anchors.topMargin: 8
                        anchors.bottomMargin: 8
                        spacing: 6

                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            text: "LAYER DEPTH"
                            font.family: "monospace"
                            font.pixelSize: 8
                            font.bold: true
                            color: "#7dd3fc"
                        }

                        // Current Layer Badge
                        Rectangle {
                            Layout.fillWidth: true
                            height: 24
                            radius: 4
                            color: "#221015"
                            border.width: 1
                            border.color: "#5c2a37"

                            Text {
                                anchors.centerIn: parent
                                width: parent.width - 6
                                horizontalAlignment: Text.AlignHCenter
                                elide: Text.ElideRight
                                text: root.layerLabelAt(Math.round(flight.depthT))
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                                color: "#fde047"
                            }
                        }

                        // Vertical Slider + Clickable Top-to-Bottom Layer Tick Column
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            spacing: 2

                            Slider {
                                id: depthSlider
                                orientation: Qt.Vertical
                                Layout.fillHeight: true
                                Layout.preferredWidth: 24
                                topPadding: 8
                                bottomPadding: 8
                                leftPadding: 2
                                rightPadding: 2
                                from: 0.0
                                to: Math.max(1.0, flight.numTaps - 1)
                                stepSize: 0.02
                                value: flight.depthT
                                enabled: flight.numTaps > 1
                                onMoved: flight.depthT = value
                            }

                            Item {
                                id: tickColumn
                                Layout.fillWidth: true
                                Layout.fillHeight: true

                                Repeater {
                                    model: Math.max(1, flight.numTaps)
                                    delegate: Rectangle {
                                        readonly property int nL: Math.max(1, flight.numTaps)
                                        readonly property int layerIdx: (nL - 1) - index
                                        readonly property int curIdx: Math.round(flight.depthT)
                                        readonly property bool isCur: layerIdx === curIdx
                                        readonly property bool isUp: layerIdx === curIdx + 1
                                        readonly property bool isDn: layerIdx === curIdx - 1
                                        readonly property real frac: nL > 1 ? (index / (nL - 1)) : 0.5

                                        width: tickColumn.width
                                        height: Math.min(20, Math.max(14, (tickColumn.height - 16) / nL))
                                        y: 8 + frac * Math.max(0, tickColumn.height - 16 - height)
                                        radius: 3
                                        color: isCur
                                            ? Qt.rgba(207 / 255, 60 / 255, 78 / 255, 0.28)
                                            : (tickMa.containsMouse ? "#241117" : "transparent")

                                        Rectangle {
                                            visible: isCur
                                            anchors.left: parent.left
                                            anchors.top: parent.top
                                            anchors.bottom: parent.bottom
                                            width: 2
                                            radius: 1
                                            color: "#f43f5e"
                                        }

                                        Text {
                                            anchors.fill: parent
                                            anchors.leftMargin: 4
                                            anchors.rightMargin: 2
                                            verticalAlignment: Text.AlignVCenter
                                            elide: Text.ElideRight
                                            text: root.layerLabelAt(layerIdx)
                                            font.family: "monospace"
                                            font.pixelSize: 8
                                            font.bold: isCur || isUp || isDn
                                            color: isCur
                                                ? "#fde047"
                                                : (isUp ? "#38bdf8"
                                                        : (isDn ? "#fa7a6b"
                                                                : (tickMa.containsMouse ? "#f5eceb" : "#9c7880")))
                                        }

                                        MouseArea {
                                            id: tickMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: flight.depthT = layerIdx
                                        }
                                    }
                                }
                            }
                        }

                        // Vertical Sweep Toggle Button
                        XenoPill {
                            Layout.fillWidth: true
                            text: flight.sweepingLayers ? "❚❚ STOP" : "↕ SWEEP"
                            active: flight.sweepingLayers
                            activeColor: "#38bdf8"
                            pillEnabled: flight.numTaps > 1
                            tip: qsTr("Continuously sweep up and down the cortical layer stack")
                            onClicked: flight.toggleSweepLayers()
                        }
                    }
                }

                // ── 3D/2D Cortical Brane Stack Viewport ──────────────────────────────────────────
                Item {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true

                    XenobraneFlight {
                        id: flight
                        anchors.fill: parent
                        source: root.tapScopeRef
                        packPath: root.packPath
                        generationBusy: backend.liveActive
                        apiBaseUrl: (backend.healthy && backend.modelLoaded)
                            ? ("http://" + (backend.host === "0.0.0.0" ? "127.0.0.1" : backend.host) + ":" + backend.port)
                            : ""
                        decodeEndpoint: (backend.healthy && backend.modelLoaded)
                            ? ("http://" + (backend.host === "0.0.0.0" ? "127.0.0.1" : backend.host) + ":" + backend.port + "/v1/xenobrane/decode_peak")
                            : ""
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

                            // Flat Brane <-> 3D Planet Morph Button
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
                                    text: flight.wrapGlobe ? "◉ 3D PLANET  ⇄  FLAT" : "⊞ FLAT BRANE  ⇄  3D PLANET"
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

                            XenoPill { text: "PANORAMIC";  onClicked: flight.setCameraPreset("panoramic") }
                            XenoPill { text: "SIDE STACK"; activeColor: "#38bdf8"; tip: qsTr("Tilt directly into the 3D Cortical Sandwich"); onClicked: flight.setCameraPreset("side_stack") }
                            XenoPill { text: "TOP-DOWN";   onClicked: flight.setCameraPreset("top") }
                            XenoPill { text: "HORIZON";    onClicked: flight.setCameraPreset("horizon") }

                            Rectangle { width: 1; height: 22; color: "#3d1f27" }

                            Rectangle {
                                height: 24
                                width: fsLbl.implicitWidth + 16
                                radius: Math.min(4, root.cornerRadius)
                                opacity: flight.numTaps > 1 ? 1.0 : 0.42
                                color: flight.fullStack ? "#7e22ce" : "#1f1024"
                                border.width: 1
                                border.color: flight.fullStack ? "#d8b4fe" : "#582c6e"
                                Text {
                                    id: fsLbl
                                    anchors.centerIn: parent
                                    text: flight.fullStack ? "▤ FULL STACK: ON" : "▤ FULL STACK: OFF"
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: flight.fullStack ? "#ffffff" : "#d8b4fe"
                                }
                                MouseArea {
                                    id: fsMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    enabled: flight.numTaps > 1
                                    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                    onClicked: flight.fullStack = !flight.fullStack
                                }
                                ToolTip.visible: fsMa.containsMouse
                                ToolTip.text: qsTr("Show wireframes for all model layers and scroll mouse wheel to slice through them")
                            }

                            Rectangle { width: 1; height: 22; color: "#3d1f27" }

                            // Live Xenobrane Pack Selector ComboBox
                            ComboBox {
                                id: packCombo
                                width: 122
                                height: 24
                                implicitHeight: 24
                                topPadding: 0
                                bottomPadding: 0
                                leftPadding: 7
                                rightPadding: 20
                                model: backend.xenobranePacks
                                currentIndex: Math.max(0, backend.xenobranePacks.indexOf(backend.xenobranePath))
                                displayText: root.shortPackName(backend.xenobranePath)
                                enabled: backend.xenobranePacks.length > 0
                                onActivated: function(idx) {
                                    if (idx >= 0 && idx < backend.xenobranePacks.length) {
                                        backend.xenobranePath = backend.xenobranePacks[idx];
                                    }
                                }

                                background: Rectangle {
                                    radius: Math.min(4, root.cornerRadius)
                                    color: "#1a0c10"
                                    border.width: 1
                                    border.color: packCombo.hovered || packCombo.pressed ? "#e4b267" : "#4a2530"
                                }
                                contentItem: Text {
                                    text: packCombo.displayText
                                    font.family: "monospace"
                                    font.pixelSize: 9
                                    font.bold: true
                                    color: "#f2c57c"
                                    verticalAlignment: Text.AlignVCenter
                                    elide: Text.ElideRight
                                }
                                indicator: Text {
                                    anchors.right: parent.right
                                    anchors.rightMargin: 6
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: "▾"
                                    font.pixelSize: 9
                                    color: "#c7a6ad"
                                }
                                delegate: ItemDelegate {
                                    required property var modelData
                                    required property int index
                                    width: Math.max(packCombo.width, 280)
                                    height: 26
                                    highlighted: packCombo.highlightedIndex === index
                                    contentItem: Text {
                                        text: root.fullPackLabel(modelData)
                                        font.family: "monospace"
                                        font.pixelSize: 9
                                        font.bold: modelData === backend.xenobranePath
                                        color: modelData === backend.xenobranePath ? "#fde047" : "#f5eceb"
                                        elide: Text.ElideMiddle
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                    background: Rectangle {
                                        color: highlighted ? "#351921" : "#180b0f"
                                    }
                                }
                                popup: Popup {
                                    y: packCombo.height + 2
                                    width: Math.max(packCombo.width, 290)
                                    implicitHeight: contentItem.implicitHeight + 4
                                    padding: 2
                                    contentItem: ListView {
                                        clip: true
                                        implicitHeight: contentHeight
                                        model: packCombo.popup.visible ? packCombo.delegateModel : null
                                        currentIndex: packCombo.highlightedIndex
                                    }
                                    background: Rectangle {
                                        color: "#180b0f"
                                        border.width: 1
                                        border.color: "#5c2b37"
                                        radius: 4
                                    }
                                }
                            }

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
                                tip: qsTr("Extract live multi-depth residuals and solve closed-form W_PK onto the Full Human Knowledge Xenobrane")
                                onClicked: backend.fitXenobraneLive(250)
                            }

                            // Active Global Locked Excitations / Ablations Indicator Pill
                            XenoPill {
                                visible: flight.lockedPinCount > 0
                                text: "LOCKED: " + flight.lockedPinCount + " ×"
                                active: true
                                activeColor: "#fbbf24"
                                tip: qsTr("Global locked concept excitations/ablations are active on every prompt — click to clear all sculpt pins & locks")
                                onClicked: flight.clearSculptPins()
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

                    // Bottom-Left Floating Cortical Stack Legend Card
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
                                Text { text: "Solid 3D Brane · Active Layer"; font.family: "monospace"; font.pixelSize: 8; color: "#ebd8db" }
                            }
                            RowLayout {
                                spacing: 6
                                Rectangle { width: 18; height: 2; color: "#38bdf8" }
                                Text { text: "Upper Ghost Brane (L+1 / Outer Shell)"; font.family: "monospace"; font.pixelSize: 8; color: "#7dd3fc" }
                            }
                            RowLayout {
                                spacing: 6
                                Rectangle { width: 18; height: 2; color: "#fa7a6b" }
                                Text { text: "Lower Ghost Brane (L−1 / Inner Shell)"; font.family: "monospace"; font.pixelSize: 8; color: "#fda4af" }
                            }
                            RowLayout {
                                spacing: 6
                                Row {
                                    spacing: 2
                                    Rectangle { width: 8; height: 2; color: "#fde047" }
                                    Rectangle { width: 8; height: 2; color: "#f472b6" }
                                }
                                Text { text: "Canopy · Gold Ribbon · Depth Pillar"; font.family: "monospace"; font.pixelSize: 8; color: "#f5d08e" }
                            }
                            Text {
                                text: flight.fullStack
                                    ? "Scroll: Scrub Full Stack · Drag 3D Orb ↑/↓: Sculpt · Shift+Click: Drop Pin"
                                    : "Hover: Focus Spike · Shift+Click: Drop Sculpt Pin · Drag 3D Orb ↑/↓"
                                font.family: "monospace"
                                font.pixelSize: 8
                                color: "#9c7880"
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
                            text: qsTr("Live token flight ribbon — send any prompt to watch cortical brane activation flight in real time")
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
                            text: flight.playingOrbit ? "❚❚ ORBIT" : "◉ ORBIT STACK"
                            active: flight.playingOrbit
                            activeColor: "#e879a8"
                            pillEnabled: flight.tokenCount > 0 && flight.numTaps > 1
                            onClicked: flight.togglePlayOrbit()
                        }
                        XenoPill {
                            text: "● LIVE"
                            active: flight.liveFollow
                            activeColor: "#4ade80"
                            tip: qsTr("Automatically lock to newest incoming tap token")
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

                        Rectangle { width: 1; height: 20; color: "#3d1f27" }

                        XenoPill {
                            text: flight.sculptMode === "impulse" ? "IMPULSE" : "SUSTAINED"
                            active: true
                            activeColor: flight.sculptMode === "impulse" ? "#a78bfa" : "#38bdf8"
                            tip: qsTr("Toggle branch steering mode: SUSTAINED holds sculpted activation through the forked answer; IMPULSE injects only at the paused token")
                            onClicked: flight.sculptMode = (flight.sculptMode === "impulse" ? "sustained" : "impulse")
                        }

                        XenoPill {
                            text: flight.branchBusy ? "⑂ BRANCHING…" : "⑂ RE-RUN FROM TOK"
                            active: flight.branchBusy || flight.sculptPins.length > 0
                            activeColor: "#34d399"
                            pillEnabled: flight.tokenCount > 0 && backend.healthy && backend.modelLoaded && !flight.branchBusy && !backend.liveActive
                            tip: qsTr("Branch counterfactual inference from the paused token with active sculpted excitations/ablations (preserves original path as ghost trail)")
                            onClicked: flight.runBranchFromCurrentToken()
                        }

                        XenoPill {
                            visible: flight.hasGhostFork
                            text: "CLR FORK"
                            activeColor: "#38bdf8"
                            tip: qsTr("Clear the translucent pre-branch ghost ribbon")
                            onClicked: flight.clearGhostFork()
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

        // ── Right 316px Side Rail: Cortical Stack Optics + Concept Search + Top-10 Mind Reader ──
        Rectangle {
            Layout.preferredWidth: 316
            Layout.fillHeight: true
            color: "#150a0d"
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: "#351b22" }

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 8

                // Card 1: Cortical Stack & Brane Optics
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
                                text: "CORTICAL STACK · OPTICS"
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

                        // Stack Gap (0.08..0.72)
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "STACK GAP"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#c084fc"; Layout.preferredWidth: 56 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.08; to: 0.72; stepSize: 0.02
                                value: flight.stackGap
                                onMoved: flight.stackGap = value
                            }
                            Text {
                                text: flight.stackGap.toFixed(2)
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#c084fc"
                                Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Context EMA
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "CTX EMA"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 56 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.0; to: 0.85; stepSize: 0.05
                                value: flight.emaBeta
                                onMoved: flight.emaBeta = value
                            }
                            Text {
                                text: flight.emaBeta.toFixed(2)
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Flight Speed
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "SPEED"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 56 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.2; to: 3.5; stepSize: 0.1
                                value: flight.flightSpeed
                                onMoved: flight.flightSpeed = value
                            }
                            Text {
                                text: flight.flightSpeed.toFixed(1) + "×"
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // fMRI Sharpness
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "SHARP"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 56 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 3.0; to: 24.0; stepSize: 0.5
                                value: flight.fmriSharpness
                                onMoved: flight.fmriSharpness = value
                            }
                            Text {
                                text: flight.fmriSharpness.toFixed(1) + "°"
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Wireframe Boldness
                        RowLayout {
                            Layout.fillWidth: true; spacing: 6
                            Text { text: "WIRE"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted; Layout.preferredWidth: 56 }
                            Slider {
                                Layout.fillWidth: true; Layout.minimumWidth: 80; implicitWidth: 110; implicitHeight: 22
                                from: 0.3; to: 3.5; stepSize: 0.1
                                value: flight.wireBoldness
                                onMoved: flight.wireBoldness = value
                            }
                            Text {
                                text: flight.wireBoldness.toFixed(1) + "×"
                                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                                Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight
                            }
                        }

                        // Compact cortical overlay toggle pills
                        Flow {
                            Layout.fillWidth: true
                            spacing: 4
                            XenoPill { text: "GHOSTS (L±1)"; active: flight.showAdjGhosts; activeColor: "#38bdf8"; onClicked: flight.showAdjGhosts = !flight.showAdjGhosts }
                            XenoPill { text: "CANOPY";       active: flight.showWire;      activeColor: "#fde047"; onClicked: flight.showWire = !flight.showWire }
                            XenoPill { text: "RIBBON";       active: flight.showRibbon;    activeColor: "#e4b267"; onClicked: flight.showRibbon = !flight.showRibbon }
                            XenoPill { text: "PILLAR";       active: flight.showOrbit;     activeColor: "#f472b6"; onClicked: flight.showOrbit = !flight.showOrbit }
                            XenoPill { text: flight.peakDecodeBusy ? "SELFIE…" : "SELFIE"; active: flight.selfIeEnabled; activeColor: "#f472b6"; tip: qsTr("Decode active peaks (>=35%) directly from the model via Patchscopes / SelfIE; quiet terrain uses the 10K atlas"); onClicked: flight.selfIeEnabled = !flight.selfIeEnabled }
                            XenoPill { text: "PEAKS";        active: flight.showPeakLabels; activeColor: "#f59e0b"; tip: qsTr("Show static Top-5 peak labels (off by default — hover brane to inspect any spike cleanly)"); onClicked: flight.showPeakLabels = !flight.showPeakLabels }
                            XenoPill { text: "DOMAINS";      active: flight.showDomainLabels; activeColor: "#34d399"; tip: qsTr("Show 20-domain continent labels across canopy"); onClicked: flight.showDomainLabels = !flight.showDomainLabels }
                            XenoPill { text: "SPIN";         active: flight.autoSpin;      activeColor: "#4ade80"; onClicked: flight.autoSpin = !flight.autoSpin }
                            XenoPill { text: "LOOP";         active: flight.loopPlayback;  activeColor: "#c7a6ad"; onClicked: flight.loopPlayback = !flight.loopPlayback }
                        }
                    }
                }

                // Card 2: Concept Search, Free-Form Extraction, 3D Sculpting & Global Locks
                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: searchCol.implicitHeight + 14
                    radius: root.cornerRadius
                    color: "#1c0e12"
                    border.width: 1
                    border.color: flight.lockedPinCount > 0 ? "#b45309" : (flight.sculptPins.length > 0 ? "#25584a" : "#3a1d25")

                    ColumnLayout {
                        id: searchCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 7
                        spacing: 5

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                text: "SEARCH · SCULPT (" + (flight.conceptCount > 0 ? root.formatCount(flight.conceptCount) : "10K") + ")"
                                font.family: "monospace"
                                font.pixelSize: 9
                                font.bold: true
                                color: "#7dd3fc"
                            }
                            Item { Layout.fillWidth: true }
                            Text {
                                visible: flight.sculptPins.length > 0
                                text: "CLEAR PINS"
                                font.family: "monospace"
                                font.pixelSize: 8
                                font.bold: true
                                color: "#f87171"
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: flight.clearSculptPins()
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 4

                            TextField {
                                id: searchField
                                Layout.fillWidth: true
                                height: 24
                                implicitHeight: 24
                                topPadding: 2
                                bottomPadding: 2
                                leftPadding: 6
                                rightPadding: 6
                                font.family: "monospace"
                                font.pixelSize: 9
                                color: "#f5eceb"
                                placeholderText: qsTr("Any concept/phrase (Enter=extract)…")
                                text: flight.searchQuery
                                onTextEdited: flight.searchQuery = text
                                onAccepted: {
                                    if (text.trim().length > 0) {
                                        if (backend.healthy && backend.modelLoaded) {
                                            flight.extractConceptQuery(text);
                                        } else if (flight.searchResults.length > 0) {
                                            flight.addSculptPinFromConcept(flight.searchResults[0].id, 1.0);
                                        }
                                    }
                                }
                                background: Rectangle {
                                    radius: 3
                                    color: "#12080b"
                                    border.width: 1
                                    border.color: searchField.activeFocus ? "#34d399" : "#3d1f27"
                                }
                            }

                            XenoPill {
                                text: flight.extractBusy ? "…" : "EXTRACT"
                                active: flight.extractBusy || searchField.text.trim().length > 0
                                activeColor: "#34d399"
                                pillEnabled: searchField.text.trim().length > 0 && backend.healthy && backend.modelLoaded && !flight.extractBusy
                                tip: qsTr("Extract exact 3072-D concept direction from model, rank Top-N nearest concepts, and place a draggable 3D sculpt handle")
                                onClicked: flight.extractConceptQuery(searchField.text)
                            }

                            XenoPill {
                                text: "×"
                                visible: flight.searchQuery.length > 0 || flight.pinnedConceptId >= 0 || flight.extractedMatches.length > 0
                                tip: qsTr("Clear search, extracted matches & ★ beacon")
                                onClicked: {
                                    searchField.text = "";
                                    flight.clearSearch();
                                }
                            }
                        }

                        // Extracted Free-Form Query + Top-N Nearest 10K Concept Matches
                        ListView {
                            Layout.fillWidth: true
                            visible: flight.extractedMatches.length > 0
                            Layout.preferredHeight: Math.min(92, flight.extractedMatches.length * 22)
                            clip: true
                            spacing: 2
                            model: flight.extractedMatches

                            delegate: Rectangle {
                                required property var modelData
                                readonly property bool isExact: !!modelData.isExtracted
                                readonly property bool isPinned: !isExact && flight.pinnedConceptId === modelData.id
                                width: ListView.view.width
                                height: 20
                                radius: 3
                                color: isExact ? "#122620" : (isPinned ? "#2e161d" : (emMa.containsMouse ? "#251117" : "#14090c"))
                                border.width: 1
                                border.color: isExact ? "#34d399" : (isPinned ? "#fde047" : "#351b22")

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 5
                                    anchors.rightMargin: 3
                                    spacing: 4

                                    Text {
                                        Layout.fillWidth: true
                                        text: (isExact ? "⊕ " : (isPinned ? "★ " : "")) + modelData.name
                                        font.family: "monospace"
                                        font.pixelSize: 9
                                        font.bold: isExact || isPinned
                                        color: isExact ? "#6ee7b7" : (isPinned ? "#fef08a" : "#ebd8db")
                                        elide: Text.ElideRight
                                    }
                                    Text {
                                        text: isExact ? "3072-D" : ((Number(modelData.cos) >= 0 ? "+" : "") + Number(modelData.cos).toFixed(2))
                                        font.family: "monospace"
                                        font.pixelSize: 8
                                        color: modelData.color
                                    }
                                    Rectangle {
                                        width: 18; height: 15; radius: 3
                                        color: emAddMa.containsMouse ? "#1e4b3c" : "#162d26"
                                        border.width: 1
                                        border.color: "#34d399"
                                        Text {
                                            anchors.centerIn: parent
                                            text: "+"
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: "#6ee7b7"
                                        }
                                        MouseArea {
                                            id: emAddMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                if (isExact) flight.addSculptPinFromExtracted(1.0);
                                                else flight.addSculptPinFromConcept(modelData.id, 1.0);
                                            }
                                        }
                                    }
                                }

                                MouseArea {
                                    id: emMa
                                    anchors.fill: parent
                                    anchors.rightMargin: 22
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onEntered: if (!isExact) flight.hoveredConceptId = modelData.id
                                    onExited: if (!isExact && flight.hoveredConceptId === modelData.id) flight.hoveredConceptId = -1
                                    onClicked: {
                                        if (isExact) flight.addSculptPinFromExtracted(1.0);
                                        else flight.pinnedConceptId = modelData.id;
                                    }
                                }
                            }
                        }

                        // Instant 10K Atlas Substring Search Results (with + quick-sculpt handle button)
                        ListView {
                            Layout.fillWidth: true
                            visible: flight.extractedMatches.length === 0 && flight.searchResults.length > 0
                            Layout.preferredHeight: Math.min(86, flight.searchResults.length * 22)
                            clip: true
                            spacing: 2
                            model: flight.searchResults

                            delegate: Rectangle {
                                required property var modelData
                                readonly property bool isPinned: flight.pinnedConceptId === modelData.id
                                width: ListView.view.width
                                height: 20
                                radius: 3
                                color: isPinned ? "#2e161d" : (shMa.containsMouse ? "#251117" : "#14090c")
                                border.width: 1
                                border.color: isPinned ? "#fde047" : "#351b22"

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 5
                                    anchors.rightMargin: 3
                                    spacing: 4

                                    Text {
                                        Layout.fillWidth: true
                                        text: (isPinned ? "★ " : "") + modelData.name
                                        font.family: "monospace"
                                        font.pixelSize: 9
                                        font.bold: isPinned
                                        color: isPinned ? "#fef08a" : "#ebd8db"
                                        elide: Text.ElideRight
                                    }
                                    Text {
                                        text: modelData.domain
                                        font.family: "monospace"
                                        font.pixelSize: 8
                                        color: modelData.color
                                        elide: Text.ElideRight
                                        Layout.maximumWidth: 74
                                    }
                                    Rectangle {
                                        width: 18; height: 15; radius: 3
                                        color: shAddMa.containsMouse ? "#1e4b3c" : "#162d26"
                                        border.width: 1
                                        border.color: "#34d399"
                                        Text {
                                            anchors.centerIn: parent
                                            text: "+"
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: "#6ee7b7"
                                        }
                                        MouseArea {
                                            id: shAddMa
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0)
                                        }
                                    }
                                }

                                MouseArea {
                                    id: shMa
                                    anchors.fill: parent
                                    anchors.rightMargin: 22
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onEntered: flight.hoveredConceptId = modelData.id
                                    onExited: if (flight.hoveredConceptId === modelData.id) flight.hoveredConceptId = -1
                                    onClicked: flight.pinnedConceptId = modelData.id
                                }
                            }
                        }

                        // Active 3D Sculpt Handles & Global Lock Controls
                        ListView {
                            Layout.fillWidth: true
                            visible: flight.sculptPins.length > 0
                            Layout.preferredHeight: Math.min(132, flight.sculptPins.length * 44)
                            clip: true
                            spacing: 4
                            model: flight.sculptPins

                            delegate: Rectangle {
                                required property var modelData
                                property real liveStr: Number(modelData.strength)
                                readonly property bool isPos: liveStr > 0.04
                                readonly property bool isNeg: liveStr < -0.04
                                readonly property bool isLocked: !!modelData.locked
                                readonly property color pinCol: isPos
                                    ? (isLocked ? "#fbbf24" : "#34d399")
                                    : (isNeg ? (isLocked ? "#c084fc" : "#818cf8") : "#cbd5e1")
                                width: ListView.view.width
                                height: 40
                                radius: 4
                                color: isLocked ? "#221417" : "#14090c"
                                border.width: 1
                                border.color: isLocked ? pinCol : "#3a2229"

                                Connections {
                                    target: flight
                                    function onSculptPinStrengthChanged(pinId, strength) {
                                        if (pinId === modelData.id && !pinSlider.pressed) {
                                            liveStr = strength;
                                        }
                                    }
                                }

                                ColumnLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 6
                                    anchors.rightMargin: 5
                                    anchors.topMargin: 3
                                    anchors.bottomMargin: 2
                                    spacing: 1

                                    RowLayout {
                                        Layout.fillWidth: true
                                        spacing: 4
                                        Text {
                                            text: isNeg ? "▼" : (isPos ? "▲" : "·")
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: pinCol
                                        }
                                        Text {
                                            Layout.fillWidth: true
                                            text: modelData.label
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: "#f5eceb"
                                            elide: Text.ElideRight
                                        }
                                        Text {
                                            text: (liveStr >= 0 ? "+" : "") + liveStr.toFixed(1)
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            font.bold: true
                                            color: pinCol
                                        }
                                        Rectangle {
                                            height: 16
                                            width: lkTxt.implicitWidth + 8
                                            radius: 3
                                            color: isLocked ? Qt.rgba(pinCol.r, pinCol.g, pinCol.b, 0.25) : "#1d0f13"
                                            border.width: 1
                                            border.color: isLocked ? pinCol : "#4a2731"
                                            Text {
                                                id: lkTxt
                                                anchors.centerIn: parent
                                                text: isLocked ? "LOCKED" : "LOCK"
                                                font.family: "monospace"
                                                font.pixelSize: 8
                                                font.bold: isLocked
                                                color: isLocked ? pinCol : "#b895a0"
                                            }
                                            MouseArea {
                                                id: lkMa
                                                anchors.fill: parent
                                                hoverEnabled: true
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: flight.toggleSculptPinLock(modelData.id)
                                            }
                                            ToolTip.visible: lkMa.containsMouse
                                            ToolTip.text: qsTr("Pin globally: (+) forces model to obsess on topic, (-) surgically blinds model to topic across all prompts")
                                        }
                                        Text {
                                            text: "×"
                                            font.family: "monospace"
                                            font.pixelSize: 10
                                            font.bold: true
                                            color: "#9c7880"
                                            MouseArea {
                                                anchors.fill: parent
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: flight.removeSculptPin(modelData.id)
                                            }
                                        }
                                    }

                                    RowLayout {
                                        Layout.fillWidth: true
                                        spacing: 4
                                        Text { text: "⊘"; font.family: "monospace"; font.pixelSize: 8; color: "#818cf8" }
                                        Slider {
                                            id: pinSlider
                                            Layout.fillWidth: true
                                            implicitHeight: 16
                                            from: -1.8
                                            to: 2.0
                                            stepSize: 0.1
                                            value: liveStr
                                            onMoved: {
                                                liveStr = value;
                                                flight.setSculptPinStrength(modelData.id, value, false);
                                            }
                                            onPressedChanged: {
                                                if (!pressed) {
                                                    flight.setSculptPinStrength(modelData.id, liveStr, true);
                                                }
                                            }
                                        }
                                        Text { text: "▲"; font.family: "monospace"; font.pixelSize: 8; color: "#34d399" }
                                    }
                                }
                            }
                        }

                        Text {
                            Layout.fillWidth: true
                            visible: flight.sculptStatus.length > 0
                            text: flight.sculptStatus
                            font.family: "monospace"
                            font.pixelSize: 8
                            color: "#6ee7b7"
                            elide: Text.ElideRight
                        }
                    }
                }

                // Card 3: Live Neuralese Mind Reader (Top-10 Resonating Concepts in 64-D Xenobrane)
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
                                text: "TOP 10 · " + root.layerLabelAt(Math.round(flight.depthT))
                                font.family: "monospace"
                                font.pixelSize: 8
                                color: "#fde047"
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

                                readonly property color barCol: modelData.color ? modelData.color
                                                              : (modelData.rank <= 3 ? "#e85d75"
                                                              : (modelData.rank <= 6 ? "#e4b267" : "#b86b7a"))
                                readonly property bool isPinned: flight.pinnedConceptId === modelData.id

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
                                            text: (isPinned ? "★ " : "") + modelData.name
                                            font.family: "monospace"
                                            font.pixelSize: 10
                                            font.bold: modelData.rank <= 3 || isPinned
                                            color: isPinned ? "#fef08a" : (modelData.rank <= 3 ? "#fff5f5" : "#e5cfd2")
                                            elide: Text.ElideRight
                                        }
                                        Text {
                                            text: Number(modelData.cos).toFixed(3)
                                            font.family: "monospace"
                                            font.pixelSize: 9
                                            color: barCol
                                        }
                                        Rectangle {
                                            width: 16; height: 14; radius: 3
                                            color: mrAddMa.containsMouse ? "#1e4b3c" : "#162620"
                                            border.width: 1
                                            border.color: mrAddMa.containsMouse ? "#34d399" : "#2e5447"
                                            Text {
                                                anchors.centerIn: parent
                                                text: "+"
                                                font.family: "monospace"
                                                font.pixelSize: 9
                                                font.bold: true
                                                color: "#6ee7b7"
                                            }
                                            MouseArea {
                                                id: mrAddMa
                                                anchors.fill: parent
                                                hoverEnabled: true
                                                cursorShape: Qt.PointingHandCursor
                                                onClicked: flight.addSculptPinFromConcept(modelData.id, 1.0)
                                            }
                                            ToolTip.visible: mrAddMa.containsMouse
                                            ToolTip.text: qsTr("Add draggable 3D sculpt handle for this concept (drag ↑ excite / ↓ ablate)")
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

                                MouseArea {
                                    anchors.fill: parent
                                    anchors.rightMargin: 20
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onEntered: flight.hoveredConceptId = modelData.id
                                    onExited: if (flight.hoveredConceptId === modelData.id) flight.hoveredConceptId = -1
                                    onClicked: flight.pinnedConceptId = (flight.pinnedConceptId === modelData.id ? -1 : modelData.id)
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
                                text: qsTr("Waiting for live residual tap stream…\nTop-10 resonating Xenobrane concepts at the scrubbed layer will appear live here.")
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
