import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import LeChaton 1.0

ApplicationWindow {
    id: win
    visible: true
    width: 1280
    height: 840
    minimumWidth: 980
    minimumHeight: 660
    title: qsTr("LeChatonFat")
    color: "#10080a"

    readonly property color brandAccent: "#cf3c4e"
    readonly property color brandAccentFg: "#fff5f5"
    readonly property color goldAccent: "#e4b267"

    Material.theme: Material.Dark
    Material.accent: brandAccent
    Material.background: "#10080a"
    Material.foreground: "#f5eceb"
    Material.roundedScale: theme.radius

    readonly property color panelBg: "#1a0d11"
    readonly property color cellBg: "#13090c"
    readonly property color borderCol: "#351b22"
    readonly property color textPrimary: "#f5eceb"
    readonly property color textMuted: "#a3828a"
    readonly property int r: Math.min(6, theme.radius)

    property int activeTab: 0  // 0=Telemetry, 1=Xenobrane, 2=Affect Lab, 3=Space, 4=Console
    property bool showShortcuts: false
    property string copiedNotice: ""

    readonly property bool anyFieldFocused:
        promptField.activeFocus || portField.activeFocus ||
        xenoTab.hasFieldFocus || affectLabTab.hasFieldFocus || spaceTab.hasFieldFocus

    Timer {
        id: copyTimer
        interval: 1500
        onTriggered: win.copiedNotice = ""
    }

    // Keyboard-first Omarchy bindings
    Shortcut { sequence: "Space"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: backend.toggleServer() }
    Shortcut { sequence: "L"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused && backend.healthy && !backend.modelBusy; onActivated: backend.toggleModelLoaded() }
    Shortcut { sequence: "R"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: backend.restartServer() }
    Shortcut { sequence: "1"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: win.activeTab = 0 }
    Shortcut { sequence: "2"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: win.activeTab = 1 }
    Shortcut { sequence: "3"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: win.activeTab = 2 }
    Shortcut { sequence: "4"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: win.activeTab = 3 }
    Shortcut { sequence: "5"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: win.activeTab = 4 }
    Shortcut { sequence: "O"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: liveDrawer.expanded = !liveDrawer.expanded }
    Shortcut { sequence: "0"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: backend.resetSteering() }
    Shortcut {
        sequence: "C"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused
        onActivated: {
            backend.copyCli();
            win.copiedNotice = qsTr("CLI copied");
            copyTimer.restart();
        }
    }
    Shortcut { sequence: "?"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: win.showShortcuts = !win.showShortcuts }
    Shortcut {
        sequence: "Escape"; context: Qt.ApplicationShortcut
        onActivated: {
            if (win.showShortcuts) win.showShortcuts = false;
            else win.contentItem.forceActiveFocus();
        }
    }
    Shortcut { sequence: "Q"; context: Qt.ApplicationShortcut; enabled: !win.anyFieldFocused; onActivated: Qt.quit() }

    component SegButton: Rectangle {
        property string text: ""
        property bool active: false
        signal clicked()
        Layout.fillWidth: true
        height: 24
        radius: Math.min(4, theme.radius)
        color: active
            ? Qt.rgba(brandAccent.r, brandAccent.g, brandAccent.b, 0.24)
            : cellBg
        border.width: 1
        border.color: active ? brandAccent : borderCol
        Text {
            anchors.centerIn: parent
            text: parent.text
            font.family: "monospace"
            font.pixelSize: 10
            font.bold: parent.active
            color: parent.active ? textPrimary : textMuted
        }
        MouseArea {
            anchors.fill: parent
            cursorShape: Qt.PointingHandCursor
            onClicked: parent.clicked()
        }
    }

    component ToggleChip: Rectangle {
        property string label: ""
        property string tip: ""
        property bool checked: false
        property bool chipEnabled: true
        signal toggled(bool v)
        height: 26
        radius: Math.min(4, theme.radius)
        opacity: chipEnabled ? 1.0 : 0.45
        color: checked
            ? Qt.rgba(brandAccent.r, brandAccent.g, brandAccent.b, 0.20)
            : cellBg
        border.width: 1
        border.color: checked ? brandAccent : borderCol
        Layout.fillWidth: true

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 8; anchors.rightMargin: 8
            spacing: 6
            Rectangle {
                width: 6; height: 6; radius: 3
                color: checked ? brandAccent : "#4d2b33"
            }
            Text {
                text: label
                font.family: "monospace"
                font.pixelSize: 10
                font.bold: checked
                color: checked ? textPrimary : textMuted
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }
        MouseArea {
            id: chipMa
            anchors.fill: parent
            hoverEnabled: true
            enabled: chipEnabled
            cursorShape: Qt.PointingHandCursor
            onClicked: parent.toggled(!parent.checked)
        }
        ToolTip.visible: chipMa.containsMouse && tip.length > 0
        ToolTip.text: tip
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── Top 44px Hardware & Daemon Bar ───────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 44
            color: "#140a0d"
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: borderCol }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12; anchors.rightMargin: 10
                spacing: 10

                RowLayout {
                    spacing: 7
                    Rectangle {
                        width: 8; height: 8; radius: 4
                        color: backend.healthy
                               ? (backend.modelBusy ? "#e4b267" : (backend.modelLoaded ? "#4ade80" : "#eb7a8d"))
                               : (backend.running ? "#e4b267" : "#6b4750")
                    }
                    Text {
                        text: "LECHATONFAT"
                        font.family: "monospace"; font.pixelSize: 13; font.bold: true; font.letterSpacing: 1.6
                        color: "#f2c57c"
                    }
                    Rectangle {
                        implicitWidth: stLbl.implicitWidth + 12
                        implicitHeight: 20
                        radius: Math.min(4, theme.radius)
                        color: backend.healthy
                               ? (backend.modelBusy ? "#2d1e0d" : (backend.modelLoaded ? "#12291c" : "#2a1219"))
                               : (backend.running ? "#2d1e0d" : "#211116")
                        border.width: 1
                        border.color: backend.healthy
                                      ? (backend.modelBusy ? "#e4b267" : (backend.modelLoaded ? "#22c55e" : brandAccent))
                                      : (backend.running ? "#e4b267" : borderCol)
                        Text {
                            id: stLbl
                            anchors.centerIn: parent
                            text: backend.statusText
                            font.family: "monospace"; font.pixelSize: 10
                            color: textPrimary
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                Repeater {
                    model: backend.gpus
                    delegate: Rectangle {
                        required property var modelData
                        implicitWidth: gpuRow.implicitWidth + 14
                        implicitHeight: 28
                        radius: Math.min(4, theme.radius)
                        color: cellBg
                        border.width: 1; border.color: borderCol
                        RowLayout {
                            id: gpuRow
                            anchors.centerIn: parent
                            spacing: 6
                            Text {
                                text: "GPU" + modelData.index + " " + modelData.name
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#e8d2d5"
                            }
                            Text {
                                text: (modelData.usedMiB / 1024).toFixed(1) + "/" + (modelData.totalMiB / 1024).toFixed(0) + "G · " + modelData.util + "%"
                                font.family: "monospace"; font.pixelSize: 10; color: textMuted
                            }
                        }
                    }
                }

                Rectangle {
                    visible: backend.healthy
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: loadBtnLbl.implicitWidth + 18
                    radius: Math.min(4, theme.radius)
                    color: backend.modelBusy ? "#2d1e0d"
                         : (backend.modelLoaded ? cellBg : "#13291c")
                    border.width: 1
                    border.color: backend.modelBusy ? "#a1722a"
                                : (backend.modelLoaded ? "#59323c" : "#22c55e")
                    Text {
                        id: loadBtnLbl
                        anchors.centerIn: parent
                        text: backend.modelBusy
                              ? (backend.modelState === "unloading" ? qsTr("UNLOADING…") : qsTr("LOADING…"))
                              : (backend.modelLoaded ? qsTr("UNLOAD (L)") : qsTr("LOAD (L)"))
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                        color: backend.modelBusy ? "#f2c57c"
                             : (backend.modelLoaded ? "#e8d2d5" : "#6ee7b7")
                    }
                    MouseArea {
                        anchors.fill: parent
                        enabled: !backend.modelBusy
                        cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                        onClicked: backend.toggleModelLoaded()
                    }
                }

                Rectangle {
                    id: startStopBtn
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: startStopLbl.implicitWidth + 22
                    radius: Math.min(5, theme.radius)
                    color: backend.running ? "#241117" : brandAccent
                    border.width: 1
                    border.color: backend.running ? "#6e2e3d" : "#eb596a"
                    Text {
                        id: startStopLbl
                        anchors.centerIn: parent
                        text: backend.running ? qsTr("Stop (Space)") : qsTr("Start (Space)")
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                        color: backend.running ? "#f5d0d5" : brandAccentFg
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.toggleServer()
                    }
                }
                ToolButton {
                    text: "?"
                    implicitWidth: 28; implicitHeight: 28
                    onClicked: win.showShortcuts = !win.showShortcuts
                }
            }
        }

        // ── Secondary 34px Tab Strip (1..5) ──────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 34
            color: "#12090c"
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: borderCol }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10; anchors.rightMargin: 10
                spacing: 6

                Repeater {
                    model: [
                        { idx: 0, label: "1 · TELEMETRY",  badge: tapScope.packetsTotal > 0 ? tapScope.phase : "" },
                        { idx: 1, label: "2 · XENOBRANE",  badge: xenoTab.tokenCount > 0 ? (xenoTab.tokenCount + " TOK") : (xenoTab.isLiveFit ? "LIVE PK" : (xenoTab.loaded ? "6-FAM" : "")) },
                        { idx: 2, label: "3 · AFFECT LAB", badge: backend.steeringActiveCount > 0 ? (backend.steeringActiveCount + " ON") : "" },
                        { idx: 3, label: "4 · SPACE",      badge: spaceTab.traceLength > 0 ? (spaceTab.traceLength + " PATH") : (spaceTab.loaded ? (Math.round(spaceTab.tokenCount / 1000) + "K") : "") },
                        { idx: 4, label: "5 · CONSOLE",    badge: "" }
                    ]
                    delegate: Rectangle {
                        required property var modelData
                        property bool sel: win.activeTab === modelData.idx
                        implicitWidth: tabRow.implicitWidth + 18
                        height: 24
                        radius: Math.min(4, theme.radius)
                        color: sel
                            ? Qt.rgba(brandAccent.r, brandAccent.g, brandAccent.b, 0.26)
                            : "transparent"
                        border.width: sel ? 1 : 0
                        border.color: brandAccent

                        RowLayout {
                            id: tabRow
                            anchors.centerIn: parent
                            spacing: 6
                            Text {
                                text: modelData.label
                                font.family: "monospace"; font.pixelSize: 10; font.bold: sel
                                color: sel ? textPrimary : textMuted
                            }
                            Rectangle {
                                visible: modelData.badge.length > 0
                                implicitWidth: bTxt.implicitWidth + 8
                                implicitHeight: 15
                                radius: 3
                                color: "#2b1319"
                                border.width: 1; border.color: "#e4b267"
                                Text {
                                    id: bTxt
                                    anchors.centerIn: parent
                                    text: modelData.badge
                                    font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                    color: "#f2c57c"
                                }
                            }
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: win.activeTab = modelData.idx
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                Text {
                    visible: win.copiedNotice.length > 0
                    text: win.copiedNotice
                    font.family: "monospace"; font.pixelSize: 10; color: goldAccent
                }
                Rectangle {
                    implicitWidth: livePillRow.implicitWidth + 14
                    height: 22
                    radius: Math.min(4, theme.radius)
                    color: liveDrawer.expanded
                        ? Qt.rgba(brandAccent.r, brandAccent.g, brandAccent.b, 0.22)
                        : cellBg
                    border.width: 1
                    border.color: backend.liveActive ? "#4ade80" : (liveDrawer.expanded ? brandAccent : borderCol)
                    RowLayout {
                        id: livePillRow
                        anchors.centerIn: parent
                        spacing: 5
                        Rectangle {
                            width: 6; height: 6; radius: 3
                            color: liveDrawer.statusColor
                        }
                        Text {
                            text: backend.liveActive
                                ? (backend.liveDecodeTps > 0.05
                                   ? qsTr("OUTPUT · %1 t/s").arg(backend.liveDecodeTps.toFixed(0))
                                   : qsTr("OUTPUT · LIVE"))
                                : qsTr("OUTPUT (O)")
                            font.family: "monospace"; font.pixelSize: 9; font.bold: backend.liveActive || liveDrawer.expanded
                            color: backend.liveActive ? "#86efac" : (liveDrawer.expanded ? textPrimary : textMuted)
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: liveDrawer.expanded = !liveDrawer.expanded
                    }
                }
                Text {
                    text: "ITAP " + tapScope.packetsTotal + " pkts  ·  " + tapScope.tokPerSec.toFixed(1) + " tok/s"
                    font.family: "monospace"; font.pixelSize: 10; color: textMuted
                }
            }
        }

        // ── Main Content Stack (5 Tabs) ──────────────────────────────────────────────────────────
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true

            // TAB 0: TELEMETRY (NemoChonk Config Rail + Live 4-Depth Oscilloscope + Multi-Turn Chat)
            RowLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 10
                visible: win.activeTab === 0

                // Left Compact Configuration Rail
                Rectangle {
                    Layout.preferredWidth: 360
                    Layout.fillHeight: true
                    radius: win.r
                    color: panelBg
                    border.width: 1; border.color: borderCol
                    clip: true

                    Flickable {
                        id: leftFlick
                        anchors.fill: parent
                        anchors.margins: 12
                        contentWidth: width
                        contentHeight: cfgCol.implicitHeight + 10
                        boundsBehavior: Flickable.StopAtBounds
                        clip: true
                        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                        ColumnLayout {
                            id: cfgCol
                            width: leftFlick.width - 4
                            spacing: 9

                            RowLayout {
                                Layout.fillWidth: true
                                Text { text: "MODEL CHECKPOINT"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                                Item { Layout.fillWidth: true }
                                Button { text: qsTr("Rescan"); flat: true; implicitHeight: 24; font.pixelSize: 10; onClicked: backend.discoverModels() }
                            }

                            ComboBox {
                                Layout.fillWidth: true
                                model: backend.models
                                currentIndex: Math.max(0, backend.models.indexOf(backend.modelDir))
                                displayText: backend.modelDir.length > 0 ? backend.modelDir.split("/").pop() : qsTr("No NemoChonk checkpoint found")
                                onActivated: function(idx) { backend.modelDir = backend.models[idx] }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                ColumnLayout {
                                    Layout.fillWidth: true; spacing: 2
                                    Text { text: "CONTEXT"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                    ComboBox {
                                        Layout.fillWidth: true
                                        property var ctxVals: [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
                                        model: ["8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"]
                                        currentIndex: Math.max(0, ctxVals.indexOf(backend.maxCtx))
                                        onActivated: function(idx) { backend.maxCtx = ctxVals[idx] }
                                    }
                                }
                                ColumnLayout {
                                    Layout.preferredWidth: 80; spacing: 2
                                    Text { text: "L2 RAM"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                    ComboBox {
                                        Layout.fillWidth: true
                                        property var gbVals: [16, 24, 28, 36, 48]
                                        model: ["16G", "24G", "28G", "36G", "48G"]
                                        currentIndex: Math.max(0, gbVals.indexOf(backend.l2Gb))
                                        onActivated: function(idx) { backend.l2Gb = gbVals[idx] }
                                    }
                                }
                                ColumnLayout {
                                    Layout.preferredWidth: 74; spacing: 2
                                    Text { text: "PORT"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                    TextField {
                                        id: portField
                                        Layout.fillWidth: true
                                        text: backend.port.toString()
                                        validator: IntValidator { bottom: 1024; top: 65535 }
                                        onEditingFinished: backend.port = parseInt(text) || 8007
                                    }
                                }
                            }

                            GridLayout {
                                Layout.fillWidth: true
                                columns: 2; columnSpacing: 6; rowSpacing: 6

                                ToggleChip {
                                    label: "SPINE FP8"; checked: backend.spineFp8
                                    tip: qsTr("Quantize attention & shared MLP spine weights to FP8-E4M3")
                                    onToggled: function(v) { backend.spineFp8 = v }
                                }
                                ToggleChip {
                                    label: "GDP FP8"; checked: backend.gdpFp8
                                    tip: qsTr("Quantize 27 GatedDeltaProduct blocks to FP8-E4M3 (more L1 MoE slots)")
                                    onToggled: function(v) { backend.gdpFp8 = v }
                                }
                                ToggleChip {
                                    label: "LM HEAD FP8"; checked: backend.lmHeadFp8
                                    tip: qsTr("Quantize 262K vocab LM head to FP8-E4M3 (+0.8 GiB L1 VRAM)")
                                    onToggled: function(v) { backend.lmHeadFp8 = v }
                                }
                                ToggleChip {
                                    label: "MTP SPEC"; checked: backend.specMtp
                                    tip: qsTr("Lossless native Multi-Token Prediction speculative decode (+30% tok/s)")
                                    onToggled: function(v) { backend.specMtp = v }
                                }
                                ToggleChip {
                                    label: "START UNLOADED"; checked: backend.startUnloaded
                                    tip: qsTr("Boot HTTP API in 0 B VRAM standby; summon on demand via LOAD (L)")
                                    onToggled: function(v) { backend.startUnloaded = v }
                                }
                                ToggleChip {
                                    label: "AUTO-LOAD"; checked: backend.autoLoad
                                    tip: qsTr("Automatically load NemoChonk into VRAM when API requests arrive")
                                    onToggled: function(v) { backend.autoLoad = v }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                visible: backend.specMtp
                                Text { text: "MTP STEPS"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; Layout.preferredWidth: 74 }
                                SegButton { text: "1"; active: backend.mtpSteps === 1; onClicked: backend.mtpSteps = 1 }
                                SegButton { text: "2"; active: backend.mtpSteps === 2; onClicked: backend.mtpSteps = 2 }
                                SegButton { text: "3"; active: backend.mtpSteps === 3; onClicked: backend.mtpSteps = 3 }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                Text { text: "REASONING"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; Layout.preferredWidth: 74 }
                                SegButton { text: "NONE"; active: backend.reasoningEffort === "none"; onClicked: backend.reasoningEffort = "none" }
                                SegButton { text: "LOW";  active: backend.reasoningEffort === "low";  onClicked: backend.reasoningEffort = "low" }
                                SegButton { text: "HIGH"; active: backend.reasoningEffort === "high"; onClicked: backend.reasoningEffort = "high" }
                                SegButton { text: "MAX";  active: backend.reasoningEffort === "max";  onClicked: backend.reasoningEffort = "max" }
                            }

                            ToggleChip {
                                Layout.fillWidth: true
                                label: "AUTO-THINK (DECISION-MODE BUDGET · LIVE)"
                                checked: backend.autoThink
                                tip: qsTr("0-output-token decision probe before every turn sets continuous thinking budget (OFF / 128–4096 / unlimited). Hot-toggles live via POST /v1/auto_think with zero reload.")
                                onToggled: function(v) { backend.autoThink = v }
                            }

                            Rectangle { Layout.fillWidth: true; height: 1; color: borderCol }

                            Text { text: "ARCHITECTURE & CACHE TOPOLOGY"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: Math.max(82, inspectText.contentHeight + 16)
                                color: cellBg; border.width: 1; border.color: borderCol; radius: win.r; clip: true
                                Text {
                                    id: inspectText
                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                    anchors.margins: 8
                                    text: backend.inspectSummary
                                    font.family: "monospace"; font.pixelSize: 10; color: "#e5cfd2"; wrapMode: Text.WrapAnywhere
                                }
                            }

                            Rectangle {
                                visible: backend.l1Slots > 0 || backend.l2Slots > 0
                                Layout.fillWidth: true
                                implicitHeight: 28
                                radius: Math.min(4, win.r)
                                color: "#261217"
                                border.width: 1; border.color: "#7a3040"
                                Text {
                                    anchors.centerIn: parent
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#f2c57c"
                                    text: "MOE CACHE · L1 VRAM " + backend.l1Slots + " SLOTS · L2 RAM " + backend.l2Slots + " SLOTS"
                                }
                            }
                        }
                    }
                }

                // Right Column: Live TapScope Oscilloscope + Streaming Quick Chat Probe
                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 10

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 210
                        radius: win.r
                        color: panelBg
                        border.width: 1; border.color: borderCol
                        clip: true

                        TapScope {
                            id: tapScope
                            anchors.fill: parent
                            anchors.margins: 1
                            socketPath: backend.tapSocket
                            tapLensPath: backend.tapLensPath
                            vocabPath: backend.vocabPath
                            accentColor: win.brandAccent
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: win.r
                        color: panelBg
                        border.width: 1; border.color: borderCol
                        clip: true

                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 8

                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                Text {
                                    text: "LIVE CHAT" + (backend.chatMessages.length > 0
                                          ? (" · " + Math.ceil(backend.chatMessages.length / 2) + " TURNS")
                                          : "")
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted
                                }
                                Item { Layout.fillWidth: true }
                                Text { text: backend.probeMeta; font.family: "monospace"; font.pixelSize: 10; color: win.goldAccent }
                                Button {
                                    text: qsTr("Xenobrane →")
                                    flat: true; implicitHeight: 26; font.pixelSize: 10
                                    onClicked: win.activeTab = 1
                                }
                                Button {
                                    text: qsTr("Clear")
                                    flat: true; implicitHeight: 26; font.pixelSize: 10
                                    enabled: backend.chatMessages.length > 0
                                    onClicked: backend.clearChat()
                                }
                            }

                            Rectangle {
                                Layout.fillWidth: true; Layout.fillHeight: true
                                color: cellBg; border.width: 1; border.color: borderCol; radius: win.r; clip: true

                                Flickable {
                                    id: chatFlick
                                    anchors.fill: parent
                                    anchors.margins: 8
                                    contentWidth: width
                                    contentHeight: chatCol.implicitHeight + 8
                                    boundsBehavior: Flickable.StopAtBounds
                                    clip: true
                                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                                    onContentHeightChanged: {
                                        if (contentHeight > height) contentY = contentHeight - height;
                                    }

                                    ColumnLayout {
                                        id: chatCol
                                        width: chatFlick.width - 6
                                        spacing: 10

                                        Text {
                                            visible: backend.chatMessages.length === 0
                                            Layout.fillWidth: true
                                            Layout.topMargin: 20
                                            horizontalAlignment: Text.AlignHCenter
                                            text: qsTr("Send a prompt to Mistral 5 NemoChonk-Nano-95B.\nLive 4-depth residual taps stream simultaneously to Telemetry, Xenobrane Flight, and Space Map.")
                                            font.pixelSize: 12
                                            color: textMuted
                                            wrapMode: Text.Wrap
                                        }

                                        Repeater {
                                            model: backend.chatMessages
                                            delegate: Rectangle {
                                                required property var modelData
                                                readonly property bool isUser: modelData.role === "user"
                                                Layout.fillWidth: true
                                                implicitHeight: msgCol.implicitHeight + 16
                                                radius: Math.min(5, win.r)
                                                color: isUser
                                                    ? Qt.rgba(win.brandAccent.r, win.brandAccent.g, win.brandAccent.b, 0.14)
                                                    : "#1c0e13"
                                                border.width: 1
                                                border.color: isUser
                                                    ? Qt.rgba(win.brandAccent.r, win.brandAccent.g, win.brandAccent.b, 0.55)
                                                    : borderCol

                                                ColumnLayout {
                                                    id: msgCol
                                                    anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                                    anchors.margins: 8
                                                    spacing: 5

                                                    RowLayout {
                                                        Layout.fillWidth: true
                                                        Text {
                                                            text: isUser ? "YOU" : "NEMOCHONK"
                                                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                                            color: isUser ? "#eb7a8d" : win.goldAccent
                                                        }
                                                        Item { Layout.fillWidth: true }
                                                        Text {
                                                            visible: !isUser && modelData.meta && modelData.meta.length > 0
                                                            text: modelData.meta || ""
                                                            font.family: "monospace"; font.pixelSize: 9; color: textMuted
                                                        }
                                                    }

                                                    Rectangle {
                                                        visible: !isUser && modelData.reasoning && modelData.reasoning.length > 0
                                                        Layout.fillWidth: true
                                                        implicitHeight: thinkTxt.contentHeight + 12
                                                        radius: Math.min(4, win.r)
                                                        color: "#12080b"
                                                        border.width: 1; border.color: "#381c23"
                                                        clip: true

                                                        TextEdit {
                                                            id: thinkTxt
                                                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                                            anchors.margins: 6
                                                            readOnly: true
                                                            selectByMouse: true
                                                            wrapMode: TextEdit.Wrap
                                                            font.pixelSize: 11
                                                            color: "#b08b93"
                                                            text: modelData.reasoning || ""
                                                        }
                                                    }

                                                    TextEdit {
                                                        visible: (modelData.content && modelData.content.length > 0) || isUser
                                                        Layout.fillWidth: true
                                                        readOnly: true
                                                        selectByMouse: true
                                                        wrapMode: TextEdit.Wrap
                                                        font.pixelSize: 12
                                                        color: textPrimary
                                                        text: modelData.content || ""
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                TextField {
                                    id: promptField
                                    Layout.fillWidth: true
                                    placeholderText: backend.healthy
                                        ? qsTr("Message NemoChonk… (Enter to send)")
                                        : qsTr("Start server first to chat")
                                    enabled: backend.healthy && !backend.probeBusy
                                    onAccepted: {
                                        var t = text;
                                        text = "";
                                        backend.sendProbe(t);
                                    }
                                }
                                Rectangle {
                                    readonly property bool canSend: backend.healthy && (backend.probeBusy || promptField.text.trim().length > 0)
                                    Layout.preferredWidth: 74
                                    Layout.preferredHeight: 38
                                    radius: Math.min(6, theme.radius)
                                    color: backend.probeBusy ? "#4a1722"
                                         : (canSend ? win.brandAccent : "#241117")
                                    border.width: 1
                                    border.color: backend.probeBusy ? "#eb596a"
                                                : (canSend ? "#eb596a" : win.borderCol)
                                    Text {
                                        anchors.centerIn: parent
                                        text: backend.probeBusy ? qsTr("Stop") : qsTr("Send")
                                        font.family: "monospace"
                                        font.pixelSize: 11
                                        font.bold: true
                                        color: parent.canSend ? win.brandAccentFg : "#7d5a62"
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        enabled: parent.canSend
                                        cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                                        onClicked: {
                                            if (backend.probeBusy) {
                                                backend.stopChat();
                                            } else {
                                                var t = promptField.text;
                                                promptField.text = "";
                                                backend.sendProbe(t);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // TAB 1: LIVE XENOBRANE ACTIVATION FLIGHT
            XenobraneTab {
                id: xenoTab
                anchors.fill: parent
                visible: win.activeTab === 1
                tapScopeRef: tapScope
                packPath: backend.xenobranePath
                accentColor: win.brandAccent
                accentFg: win.brandAccentFg
                panelBg: win.panelBg
                cellBg: win.cellBg
                borderCol: win.borderCol
                textPrimary: win.textPrimary
                textMuted: win.textMuted
                cornerRadius: win.r
            }

            // TAB 2: LIVE AFFECT LAB (40L / 3-Stream Wide Residual)
            AffectLabTab {
                id: affectLabTab
                anchors.fill: parent
                visible: win.activeTab === 2
                accentColor: win.brandAccent
                accentFg: win.brandAccentFg
                panelBg: win.panelBg
                cellBg: win.cellBg
                borderCol: win.borderCol
                textPrimary: win.textPrimary
                textMuted: win.textMuted
                cornerRadius: win.r
            }

            // TAB 3: 262K TEKKEN v15 EMBEDDED VOCABULARY SPACE MAP
            SpaceTab {
                id: spaceTab
                anchors.fill: parent
                visible: win.activeTab === 3
                tapScopeRef: tapScope
                spacePath: backend.spacePath
                accentColor: win.brandAccent
                accentFg: win.brandAccentFg
                panelBg: win.panelBg
                cellBg: win.cellBg
                borderCol: win.borderCol
                textPrimary: win.textPrimary
                textMuted: win.textMuted
                cornerRadius: win.r
            }

            // TAB 4: FULL-HEIGHT SERVER CONSOLE & CLI PREVIEW
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 10
                spacing: 10
                visible: win.activeTab === 4

                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: cliText.contentHeight + 36
                    radius: win.r; color: panelBg; border.width: 1; border.color: borderCol; clip: true
                    ColumnLayout {
                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                        anchors.margins: 10; spacing: 4
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "LAUNCH COMMAND"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                            Item { Layout.fillWidth: true }
                            Button {
                                text: qsTr("Copy CLI (C)")
                                flat: true; implicitHeight: 24; font.pixelSize: 10
                                onClicked: { backend.copyCli(); win.copiedNotice = qsTr("CLI copied"); copyTimer.restart(); }
                            }
                            Button { text: qsTr("Restart (R)"); flat: true; implicitHeight: 24; font.pixelSize: 10; enabled: backend.running; onClicked: backend.restartServer() }
                            Button { text: qsTr("Clear Logs"); flat: true; implicitHeight: 24; font.pixelSize: 10; onClicked: backend.clearLogs() }
                        }
                        Text {
                            id: cliText
                            Layout.fillWidth: true
                            text: backend.cliPreview
                            font.family: "monospace"; font.pixelSize: 10; color: "#c9adb2"; wrapMode: Text.WrapAnywhere
                        }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true; Layout.fillHeight: true
                    radius: win.r; color: cellBg; border.width: 1; border.color: borderCol; clip: true
                    ScrollView {
                        anchors.fill: parent; anchors.margins: 6; clip: true
                        TextArea {
                            readOnly: true
                            selectByMouse: true
                            wrapMode: TextEdit.WrapAnywhere
                            font.family: "monospace"; font.pixelSize: 11; color: "#c9adb2"
                            text: backend.logs
                            background: Item {}
                            onTextChanged: cursorPosition = length
                        }
                    }
                }
            }
        }

        // ── Persistent Always-On Live Output Monitor Drawer (visible across all tabs) ───────────
        LiveOutputDrawer {
            id: liveDrawer
            Layout.fillWidth: true
            maxExpandedHeight: Math.max(200, Math.round(win.height * 0.58))
            accentColor: win.brandAccent
            panelBg: win.panelBg
            cellBg: win.cellBg
            borderCol: win.borderCol
            textPrimary: win.textPrimary
            textMuted: win.textMuted
            cornerRadius: win.r
            onCopied: {
                win.copiedNotice = qsTr("Output copied");
                copyTimer.restart();
            }
        }
    }

    // Keyboard shortcuts modal overlay (?)
    Rectangle {
        anchors.fill: parent
        visible: win.showShortcuts
        color: "#aa0a0406"
        MouseArea { anchors.fill: parent; onClicked: win.showShortcuts = false }

        Rectangle {
            anchors.centerIn: parent
            width: 420
            height: scCol.implicitHeight + 36
            color: panelBg
            border.color: win.brandAccent; border.width: 1
            radius: win.r

            ColumnLayout {
                id: scCol
                anchors.fill: parent; anchors.margins: 18; spacing: 8
                Text { text: "KEYBOARD SHORTCUTS"; font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: win.goldAccent }
                Repeater {
                    model: [
                        ["1 – 5", qsTr("Switch Telemetry / Xenobrane / Affect Lab / Space / Console")],
                        ["O",     qsTr("Expand / collapse always-on Live Output drawer")],
                        ["Space", qsTr("Start / Stop lechaton-serve")],
                        ["L",     qsTr("Load / Unload model VRAM (POST /v1/load | /v1/unload)")],
                        ["R",     qsTr("Restart server")],
                        ["0",     qsTr("Reset all live steering vectors to neutral")],
                        ["C",     qsTr("Copy full CLI command")],
                        ["?",     qsTr("Toggle shortcut sheet")],
                        ["Esc",   qsTr("Dismiss overlay / unfocus input")],
                        ["Q",     qsTr("Quit LeChatonFat")]
                    ]
                    delegate: RowLayout {
                        required property var modelData
                        Layout.fillWidth: true
                        Text { text: modelData[0]; font.family: "monospace"; font.bold: true; font.pixelSize: 11; color: textPrimary; Layout.preferredWidth: 68 }
                        Text { text: modelData[1]; font.pixelSize: 11; color: "#e5cfd2"; Layout.fillWidth: true; wrapMode: Text.Wrap }
                    }
                }
            }
        }
    }
}
