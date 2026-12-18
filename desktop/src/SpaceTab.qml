import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import LeChaton 1.0

// 262K-Token Tekken v15 Embedded Vocabulary Space Map Viewer for NemoChonk-Nano-95B:
// Depth-fogged 3D/2D point cloud + search + Geodesic 30-NN Stars + interactive script legend +
// live NemoChonk token & D0..D3 branch trajectory + 4D playback.
Item {
    id: root

    property var tapScopeRef: null
    property string spacePath: ""
    property color accentColor: "#cf3c4e"
    property color accentFg: "#fff5f5"
    property color panelBg: "#1a0d11"
    property color cellBg: "#13090c"
    property color borderCol: "#351b22"
    property color textPrimary: "#f5eceb"
    property color textMuted: "#a3828a"
    property int cornerRadius: 5

    property bool legendOpen: true
    readonly property bool hasFieldFocus: spaceSearchInput.activeFocus
    readonly property bool loaded: spaceView.loaded
    readonly property int tokenCount: spaceView.tokenCount
    readonly property int traceLength: spaceView.traceLength

    component SpacePill: Rectangle {
        property string text: ""
        property bool active: false
        property bool pillEnabled: true
        signal clicked()
        height: 22
        implicitWidth: pl.implicitWidth + 11
        radius: Math.min(4, root.cornerRadius)
        opacity: pillEnabled ? 1.0 : 0.45
        color: active ? Qt.rgba(Qt.color(root.accentColor).r, Qt.color(root.accentColor).g, Qt.color(root.accentColor).b, 0.24) : "#1a0d11"
        border.width: 1
        border.color: active ? root.accentColor : root.borderCol
        Text {
            id: pl
            anchors.centerIn: parent
            text: parent.text
            font.family: "monospace"
            font.pixelSize: 9
            font.bold: parent.active
            color: parent.active ? root.textPrimary : root.textMuted
        }
        MouseArea {
            anchors.fill: parent
            enabled: parent.pillEnabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: parent.clicked()
        }
    }

    SpaceViewerItem {
        id: spaceView
        anchors.fill: parent
        source: root.tapScopeRef
        spacePath: root.spacePath
        accentColor: root.accentColor
    }

    // ── Top Floating Control Bar ───────────────────────────────────────────────────────────────────
    Rectangle {
        id: topBar
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 8
        height: topFlow.implicitHeight + 10
        radius: root.cornerRadius
        color: Qt.rgba(24 / 255, 11 / 255, 15 / 255, 0.90)
        border.width: 1
        border.color: root.borderCol

        Flow {
            id: topFlow
            anchors.fill: parent
            anchors.margins: 5
            spacing: 5

            TextField {
                id: spaceSearchInput
                width: 156
                height: 24
                topPadding: 2; bottomPadding: 2
                leftPadding: 6; rightPadding: 6
                font.family: "monospace"; font.pixelSize: 10
                placeholderText: spaceView.loaded
                    ? ("Search " + Math.round(spaceView.tokenCount / 1000) + "K tokens...")
                    : "Search tokens..."
                onAccepted: spaceView.search(text)
            }
            SpacePill {
                text: "CLR"
                visible: spaceSearchInput.text.length > 0 || spaceView.selectionText.length > 0
                onClicked: {
                    spaceSearchInput.text = "";
                    spaceView.clearSelection();
                }
            }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill { text: "A3 3D";     active: spaceView.viewMode === "A3";  onClicked: spaceView.viewMode = "A3" }
            SpacePill { text: "A3L LOCAL"; active: spaceView.viewMode === "A3L"; onClicked: spaceView.viewMode = "A3L" }
            SpacePill { text: "A2 2D";     active: spaceView.viewMode === "A2";  onClicked: spaceView.viewMode = "A2" }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill { text: "CAT";  active: spaceView.colorMode === "cat";  onClicked: spaceView.colorMode = "cat" }
            SpacePill { text: "NORM"; active: spaceView.colorMode === "norm"; onClicked: spaceView.colorMode = "norm" }
            SpacePill { text: "FID";  active: spaceView.colorMode === "fid";  onClicked: spaceView.colorMode = "fid" }
            SpacePill { text: "ISO";  active: spaceView.colorMode === "iso";  onClicked: spaceView.colorMode = "iso" }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill { text: "REGIONS";   active: spaceView.showRegions;  onClicked: spaceView.showRegions = !spaceView.showRegions }
            SpacePill { text: "TRACE";     active: spaceView.traceEnabled; onClicked: spaceView.traceEnabled = !spaceView.traceEnabled }
            SpacePill { text: "ORBIT";     active: spaceView.autoOrbit;    onClicked: spaceView.autoOrbit = !spaceView.autoOrbit }
            SpacePill { text: "FRAME";     visible: spaceView.traceLength > 0; onClicked: spaceView.frameTrace() }
            SpacePill { text: "CLR TRACE"; visible: spaceView.traceLength > 0; onClicked: spaceView.clearTrace() }
            SpacePill { text: "RESET";     onClicked: spaceView.resetCamera() }
            SpacePill { text: "LEGEND";    active: root.legendOpen; onClicked: root.legendOpen = !root.legendOpen }

            Rectangle { width: 1; height: 22; color: root.borderCol }

            SpacePill {
                text: backend.spaceBuildBusy ? "BUILDING…" : (spaceView.loaded ? "REBUILD" : "BUILD SPACE")
                active: backend.spaceBuildBusy || !spaceView.loaded
                pillEnabled: !backend.spaceBuildBusy && backend.modelDir.length > 0
                onClicked: backend.buildEmbedSpace()
            }
        }
    }

    // ── Right Floating Interactive Category Legend ────────────────────────────────────────────────
    Rectangle {
        visible: root.legendOpen && spaceView.loaded && spaceView.categories.length > 0
        anchors.top: topBar.bottom
        anchors.right: parent.right
        anchors.topMargin: 8
        anchors.rightMargin: 8
        width: 176
        height: Math.min(parent.height - topBar.height - 96, legList.contentHeight + 28)
        radius: root.cornerRadius
        color: Qt.rgba(24 / 255, 11 / 255, 15 / 255, 0.88)
        border.width: 1
        border.color: root.borderCol

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 6
            spacing: 4

            RowLayout {
                Layout.fillWidth: true
                Text {
                    text: "CATEGORIES (CLICK)"
                    font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: root.textMuted
                }
                Item { Layout.fillWidth: true }
                Text {
                    text: "×"
                    font.family: "monospace"; font.pixelSize: 10; color: root.textMuted
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.legendOpen = false }
                }
            }

            ListView {
                id: legList
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                spacing: 2
                model: spaceView.categories
                delegate: Rectangle {
                    required property var modelData
                    width: ListView.view.width
                    height: 17
                    color: "transparent"
                    opacity: modelData.hidden ? 0.34 : 1.0

                    RowLayout {
                        anchors.fill: parent
                        spacing: 5
                        Rectangle {
                            width: 7; height: 7; radius: 4
                            color: modelData.color
                        }
                        Text {
                            Layout.fillWidth: true
                            text: modelData.name
                            font.family: "monospace"; font.pixelSize: 9
                            font.strikeout: modelData.hidden
                            color: root.textPrimary
                            elide: Text.ElideRight
                        }
                        Text {
                            text: modelData.count >= 1000 ? ((modelData.count / 1000.0).toFixed(1) + "k") : String(modelData.count)
                            font.family: "monospace"; font.pixelSize: 8; color: root.textMuted
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: spaceView.toggleCategory(modelData.name)
                    }
                }
            }
        }
    }

    // ── Bottom-Left Selection / NN-Star Info Pill ─────────────────────────────────────────────────
    Rectangle {
        visible: spaceView.selectionText.length > 0
        anchors.left: parent.left
        anchors.bottom: playbackDock.visible ? playbackDock.top : statusStrip.top
        anchors.margins: 8
        width: Math.min(parent.width - 196, selRow.implicitWidth + 20)
        height: 26
        radius: 4
        color: Qt.rgba(24 / 255, 11 / 255, 15 / 255, 0.94)
        border.width: 1
        border.color: root.accentColor

        RowLayout {
            id: selRow
            anchors.fill: parent
            anchors.leftMargin: 8; anchors.rightMargin: 8
            spacing: 6
            Text {
                Layout.fillWidth: true
                text: spaceView.selectionText
                font.family: "monospace"; font.pixelSize: 9; color: root.textPrimary
                elide: Text.ElideRight
            }
            Text {
                text: "×"
                font.family: "monospace"; font.pixelSize: 11; color: root.accentColor
                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: spaceView.clearSelection() }
            }
        }
    }

    // ── Bottom 4D Playback Dock & Follow-Along Token Strip ─────────────────────────────────────────
    Rectangle {
        id: playbackDock
        visible: spaceView.loaded && spaceView.traceEnabled && spaceView.traceLength > 0
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: statusStrip.top
        anchors.leftMargin: 8
        anchors.rightMargin: 8
        anchors.bottomMargin: 6
        height: 58
        radius: root.cornerRadius
        color: Qt.rgba(24 / 255, 11 / 255, 15 / 255, 0.92)
        border.width: 1
        border.color: root.borderCol

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 5
            spacing: 4

            RowLayout {
                Layout.fillWidth: true
                spacing: 5
                SpacePill {
                    text: spaceView.playing ? "❚❚ PAUSE" : "▶ PLAY 4D"
                    active: spaceView.playing
                    onClicked: spaceView.togglePlay()
                }
                SpacePill { text: "STEP"; onClicked: spaceView.stepForward() }
                SpacePill { text: "RESET"; visible: spaceView.playbackActive; onClicked: spaceView.resetPlayback() }
                SpacePill {
                    text: spaceView.playSpeed.toFixed(1) + "×"
                    onClicked: spaceView.playSpeed = (spaceView.playSpeed < 0.8 ? 1.0 : (spaceView.playSpeed < 1.5 ? 2.0 : 0.5))
                }
                SpacePill {
                    text: "LABELS"
                    active: spaceView.showTraceLabels
                    onClicked: spaceView.showTraceLabels = !spaceView.showTraceLabels
                }
                Text {
                    text: spaceView.playbackStatus.length > 0
                          ? spaceView.playbackStatus
                          : (spaceView.traceLength + " live tokens"
                             + (root.tapScopeRef && root.tapScopeRef.tapLensActive ? " · D0→D3 branches active" : "")
                             + " · click chip to jump · drag=orbit · click cloud=30-NN star")
                    font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                    elide: Text.ElideRight; Layout.fillWidth: true
                }
            }

            ListView {
                Layout.fillWidth: true
                Layout.preferredHeight: 20
                orientation: ListView.Horizontal
                clip: true
                spacing: 3
                model: spaceView.traceTokens
                delegate: Rectangle {
                    required property var modelData
                    readonly property bool isCur: spaceView.playbackActive && spaceView.playStep === modelData.step
                    readonly property bool isFut: spaceView.playbackActive && modelData.step > spaceView.playStep
                    height: 18
                    width: tokChipTxt.implicitWidth + 8
                    radius: 3
                    opacity: isFut ? 0.25 : 1.0
                    color: isCur
                           ? modelData.color
                           : Qt.rgba(Qt.color(modelData.color).r, Qt.color(modelData.color).g, Qt.color(modelData.color).b, modelData.thinking ? 0.10 : 0.16)
                    border.width: 1
                    border.color: isCur ? "#ffffff" : (modelData.thinking ? "#e879a8" : modelData.color)
                    Text {
                        id: tokChipTxt
                        anchors.centerIn: parent
                        text: modelData.tok
                        font.family: "monospace"; font.pixelSize: 9; font.bold: isCur
                        color: isCur ? "#140609" : root.textPrimary
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: spaceView.jumpToStep(modelData.step)
                    }
                }
            }
        }
    }

    // ── Bottom Status Strip ────────────────────────────────────────────────────────────────────────
    Rectangle {
        id: statusStrip
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        height: 24
        color: "#140a0d"
        Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: root.borderCol }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 10; anchors.rightMargin: 10
            spacing: 12
            Text {
                text: backend.spaceBuildBusy
                      ? ("Building space: " + backend.spaceBuildStatus)
                      : (backend.spaceBuildStatus.length > 0 && !spaceView.loaded
                         ? backend.spaceBuildStatus
                         : spaceView.statusText)
                font.family: "monospace"; font.pixelSize: 9
                color: backend.spaceBuildBusy ? root.accentColor : root.textMuted
                elide: Text.ElideRight; Layout.fillWidth: true
            }
            Text {
                text: "L-DRAG: ORBIT · R-DRAG: PAN · WHEEL: ZOOM · CLICK: 30-NN STAR · DBL-CLICK: RESET"
                font.family: "monospace"; font.pixelSize: 8; color: "#785760"
            }
        }
    }
}
