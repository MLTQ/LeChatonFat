import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Live Affect Lab for NemoChonk-Nano-95B (40 Blocks / 3-Stream Wide Residual S0, S1, S2):
// - One-click "+ DISCOVER" any affect/concept + "+ SEED 8 CORE AFFECTS" instant bank
// - Bipolar (- Opposite <-> + Affect) sliders with 3-stream Wide Residual bitmasks & layer bands
// - Live 3-Way (-1.0 / 0.0 / +1.0) side-by-side comparison probe
Item {
    id: root
    property color accentColor: "#cf3c4e"
    property color accentFg: "#fff5f5"
    property color panelBg: "#1a0d11"
    property color cellBg: "#13090c"
    property color borderCol: "#351b22"
    property color textPrimary: "#f5eceb"
    property color textMuted: "#a3828a"
    property int cornerRadius: 5

    property string selectedSlug: ""
    property string confirmDeleteSlug: ""
    property string filterText: ""

    readonly property bool hasFieldFocus:
        discoverLabelInput.activeFocus || discoverCueInput.activeFocus ||
        filterInput.activeFocus || probePromptInput.activeFocus

    Timer {
        id: delTimer
        interval: 2600
        onTriggered: root.confirmDeleteSlug = ""
    }

    Connections {
        target: backend
        function onAffectDiscovered(slug) {
            root.selectedSlug = slug;
            discoverLabelInput.text = "";
            discoverCueInput.text = "";
        }
        function onSteeringChanged() {
            var all = backend.steeringVectors;
            if (all.length === 0) { root.selectedSlug = ""; return; }
            for (var i = 0; i < all.length; ++i) {
                if (all[i].slug === root.selectedSlug) return;
            }
            root.selectedSlug = all[0].slug;
        }
    }

    function filteredVectors() {
        var q = root.filterText.trim().toLowerCase();
        var all = backend.steeringVectors;
        if (!q) return all;
        var out = [];
        for (var i = 0; i < all.length; ++i) {
            var a = all[i];
            var hay = ((a.label || "") + " " + (a.slug || "") + " " + (a.opposite || "") + " " + (a.description || "")).toLowerCase();
            if (hay.indexOf(q) >= 0) out.push(a);
        }
        return out;
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // ── Top Control Strip ────────────────────────────────────────────────────────────────────
        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            Rectangle {
                width: 7; height: 7; radius: 4
                color: backend.steeringActiveCount > 0 ? "#34d399" : "#6b4750"
            }
            Text {
                text: "AFFECT LAB · " + backend.modelLayers + "L / " + backend.modelStreams + "-STREAM WIDE RESID"
                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.textPrimary
            }

            Rectangle {
                implicitHeight: 24; implicitWidth: seedLbl.implicitWidth + 16
                radius: Math.min(4, root.cornerRadius)
                color: (backend.healthy && !backend.steeringBusy) ? "#2b1219" : "#1d0f13"
                border.width: 1
                border.color: (backend.healthy && !backend.steeringBusy) ? root.accentColor : root.borderCol
                Text {
                    id: seedLbl
                    anchors.centerIn: parent
                    text: "+ SEED 8 CORE AFFECTS"
                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                    color: (backend.healthy && !backend.steeringBusy) ? "#f2c57c" : root.textMuted
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    enabled: backend.healthy && !backend.steeringBusy
                    onClicked: backend.seedCoreAffects()
                }
            }

            Item { Layout.fillWidth: true }

            Text {
                visible: backend.steeringApplyMs >= 0
                font.family: "monospace"; font.pixelSize: 10; color: "#6ee7b7"
                text: "HOT-SWAP " + backend.steeringApplyMs.toFixed(2) + " ms"
            }

            Rectangle {
                implicitHeight: 24; implicitWidth: 90
                radius: Math.min(4, root.cornerRadius)
                color: "#221417"; border.width: 1; border.color: "#7f1d1d"
                Text { anchors.centerIn: parent; text: "RESET [0]"; font.family: "monospace"; font.pixelSize: 10; color: "#fca5a5" }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.resetSteering()
                }
            }
        }

        // ── One-Click Discover Concept + Filter Bar ──────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: backend.steeringStatus.length > 0 ? 64 : 40
            radius: root.cornerRadius
            color: root.panelBg
            border.width: 1
            border.color: backend.steeringBusy ? root.accentColor : root.borderCol

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 6
                spacing: 4

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    TextField {
                        id: discoverLabelInput
                        Layout.preferredWidth: 185
                        Layout.preferredHeight: 28
                        topPadding: 3; bottomPadding: 3
                        enabled: backend.healthy && !backend.steeringBusy
                        font.family: "monospace"; font.pixelSize: 10
                        placeholderText: "New affect (e.g. Nostalgia / Modern)..."
                        onAccepted: if (text.trim().length > 0) backend.discoverAffect(text, discoverCueInput.text)
                    }

                    TextField {
                        id: discoverCueInput
                        Layout.fillWidth: true
                        Layout.preferredHeight: 28
                        topPadding: 3; bottomPadding: 3
                        enabled: backend.healthy && !backend.steeringBusy
                        font.family: "monospace"; font.pixelSize: 10
                        placeholderText: "Behavioral cue (optional, e.g. 'wistful memory vs sharp present')"
                        onAccepted: if (discoverLabelInput.text.trim().length > 0) backend.discoverAffect(discoverLabelInput.text, text)
                    }

                    Rectangle {
                        Layout.preferredHeight: 28; Layout.preferredWidth: 106
                        radius: Math.min(4, root.cornerRadius)
                        property bool ready: backend.healthy && !backend.steeringBusy && discoverLabelInput.text.trim().length > 0
                        color: ready ? root.accentColor : "#231116"
                        border.width: 1; border.color: ready ? root.accentColor : root.borderCol
                        Text {
                            anchors.centerIn: parent
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                            color: parent.ready ? root.accentFg : root.textMuted
                            text: backend.steeringBusy ? "WORKING..." : "+ DISCOVER"
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            enabled: parent.ready
                            onClicked: backend.discoverAffect(discoverLabelInput.text, discoverCueInput.text)
                        }
                    }

                    Rectangle { Layout.preferredWidth: 1; Layout.preferredHeight: 20; color: root.borderCol }

                    TextField {
                        id: filterInput
                        Layout.preferredWidth: 140
                        Layout.preferredHeight: 28
                        topPadding: 3; bottomPadding: 3
                        font.family: "monospace"; font.pixelSize: 10
                        placeholderText: "Filter affects..."
                        onTextChanged: root.filterText = text
                    }
                }

                RowLayout {
                    visible: backend.steeringStatus.length > 0
                    Layout.fillWidth: true
                    spacing: 6
                    Rectangle {
                        width: 6; height: 6; radius: 3
                        color: backend.steeringBusy ? root.accentColor : "#34d399"
                    }
                    Text {
                        Layout.fillWidth: true
                        text: backend.steeringStatus
                        font.family: "monospace"; font.pixelSize: 9
                        color: backend.steeringBusy ? root.textPrimary : "#6ee7b7"
                        elide: Text.ElideRight
                    }
                    Text {
                        visible: !backend.steeringBusy
                        text: "×"
                        font.family: "monospace"; font.pixelSize: 11; color: root.textMuted
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.clearSteeringStatus() }
                    }
                }
            }
        }

        // ── Bipolar Affect Sliders List ──────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: root.cornerRadius
            color: "#11080b"
            border.width: 1; border.color: root.borderCol
            clip: true

            Text {
                anchors.centerIn: parent
                visible: backend.steeringVectors.length === 0
                horizontalAlignment: Text.AlignHCenter
                text: qsTr("No affects loaded yet.\nClick '+ SEED 8 CORE AFFECTS' above or type any concept into '+ DISCOVER' to extract live NemoChonk 3-stream directions.")
                font.pixelSize: 12
                color: root.textMuted
            }

            ListView {
                anchors.fill: parent
                anchors.margins: 8
                clip: true
                spacing: 7
                model: {
                    var _d1 = backend.steeringVectors;
                    var _d2 = root.filterText;
                    return root.filteredVectors();
                }
                delegate: Rectangle {
                    id: affectCard
                    required property var modelData
                    readonly property bool isSel: root.selectedSlug === modelData.slug
                    width: ListView.view.width
                    height: (isSel && backend.modelStreams > 1) ? 110 : 86
                    radius: root.cornerRadius
                    color: isSel ? "#241117" : root.cellBg
                    border.width: 1
                    border.color: Math.abs(modelData.strength) >= 0.02 ? root.accentColor
                                : (isSel ? "#592b37" : root.borderCol)

                    MouseArea {
                        anchors.fill: parent
                        onClicked: root.selectedSlug = modelData.slug
                    }

                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 8
                        spacing: 3

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Text {
                                text: modelData.label
                                font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: root.textPrimary
                            }
                            Rectangle {
                                visible: modelData.rms_distributed === true
                                implicitWidth: rmsBadge.implicitWidth + 8; implicitHeight: 16; radius: 3
                                color: "#2c131b"; border.width: 1; border.color: "#cf3c4e"
                                Text { id: rmsBadge; anchors.centerIn: parent; text: "RMS-DIST"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#f5b8c2" }
                            }
                            Text {
                                text: "L" + modelData.layer_start + "–L" + modelData.layer_end +
                                      (modelData.snr > 0 ? ("  ·  SNR " + Number(modelData.snr).toFixed(2)) : "") +
                                      (modelData.description ? ("  ·  " + modelData.description) : "")
                                font.family: "monospace"; font.pixelSize: 9; color: root.textMuted
                                elide: Text.ElideRight; Layout.fillWidth: true
                            }
                            Text {
                                text: (modelData.strength > 0 ? "+" : "") + Number(modelData.strength).toFixed(2)
                                font.family: "monospace"; font.pixelSize: 12; font.bold: true
                                color: modelData.strength > 0.02 ? "#34d399"
                                     : (modelData.strength < -0.02 ? "#fbbf24" : root.textMuted)
                            }
                            Rectangle {
                                readonly property bool armed: root.confirmDeleteSlug === modelData.slug
                                Layout.preferredHeight: 18
                                Layout.preferredWidth: armed ? 42 : 20
                                radius: 3
                                color: armed ? "#450a0a" : "transparent"
                                border.width: 1; border.color: armed ? "#dc2626" : "#3d1f27"
                                Text {
                                    anchors.centerIn: parent
                                    text: parent.armed ? "DEL?" : "×"
                                    font.family: "monospace"
                                    font.pixelSize: parent.armed ? 9 : 11
                                    font.bold: parent.armed
                                    color: parent.armed ? "#fca5a5" : root.textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (root.confirmDeleteSlug === modelData.slug) {
                                            delTimer.stop();
                                            root.confirmDeleteSlug = "";
                                            backend.deleteSteering(modelData.slug);
                                        } else {
                                            root.confirmDeleteSlug = modelData.slug;
                                            delTimer.restart();
                                        }
                                    }
                                }
                            }
                        }

                        Text {
                            Layout.fillWidth: true
                            text: {
                                var tn = modelData.top_neurons || "";
                                if (tn.length > 0) return "CHANNELS: " + tn;
                                return "WIDE RESID: L" + modelData.layer_start + "–L" + modelData.layer_end + " (" + (modelData.dim || 3072) + " ch)";
                            }
                            font.family: "monospace"; font.pixelSize: 9; color: "#ba949c"
                            elide: Text.ElideRight
                        }

                        // Bipolar Slider: - Opposite  <===[]===>  + Label
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Text {
                                text: "− " + (modelData.opposite || "Opposite").split('/')[0].trim()
                                font.family: "monospace"; font.pixelSize: 9; color: "#d97706"
                                Layout.preferredWidth: 100; elide: Text.ElideRight
                            }
                            Slider {
                                Layout.fillWidth: true
                                from: modelData.rms_distributed === true ? -1.5 : -2.0
                                to: modelData.rms_distributed === true ? 1.5 : 2.0
                                stepSize: 0.05
                                value: modelData.strength
                                onMoved: {
                                    root.selectedSlug = modelData.slug;
                                    backend.updateSteering(modelData.slug, value, modelData.layer_start, modelData.layer_end, modelData.stream_mask);
                                }
                            }
                            Text {
                                text: "+ " + (modelData.label || "").split('/')[0].trim()
                                font.family: "monospace"; font.pixelSize: 9; color: "#10b981"
                                Layout.preferredWidth: 100; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight
                            }
                        }

                        // NemoChonk 3-Stream Wide Residual Selector & Layer Band Presets
                        RowLayout {
                            visible: isSel && backend.modelStreams > 1
                            Layout.fillWidth: true
                            spacing: 5
                            Text { text: "3-STREAM WIDE RESID:"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                            Repeater {
                                model: backend.modelStreams
                                delegate: Rectangle {
                                    property bool on: ((affectCard.modelData.stream_mask >> index) & 1) !== 0
                                    width: 32; height: 18; radius: 3
                                    color: on ? Qt.rgba(root.accentColor.r, root.accentColor.g, root.accentColor.b, 0.24) : "#1a0d11"
                                    border.width: 1; border.color: on ? root.accentColor : root.borderCol
                                    Text {
                                        anchors.centerIn: parent; text: "S" + index
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: on
                                        color: on ? root.textPrimary : root.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            var nm = affectCard.modelData.stream_mask ^ (1 << index);
                                            if (nm === 0) nm = (1 << index);
                                            backend.updateSteering(affectCard.modelData.slug, affectCard.modelData.strength, affectCard.modelData.layer_start, affectCard.modelData.layer_end, nm);
                                        }
                                    }
                                }
                            }
                            Item { Layout.fillWidth: true }

                            Text { text: "BAND:"; font.family: "monospace"; font.pixelSize: 9; color: root.textMuted }
                            Repeater {
                                model: [
                                    { tag: "MID 16-28", l0: 16, l1: 28 },
                                    { tag: "GDP 10-30", l0: 10, l1: 30 },
                                    { tag: "ALL 0-39",  l0: 0,  l1: Math.max(0, backend.modelLayers - 1) }
                                ]
                                delegate: Rectangle {
                                    required property var modelData
                                    readonly property bool activeBand:
                                        (affectCard.modelData.layer_start === modelData.l0 && affectCard.modelData.layer_end === modelData.l1)
                                    implicitWidth: bandLbl.implicitWidth + 10; height: 18; radius: 3
                                    color: activeBand ? Qt.rgba(root.accentColor.r, root.accentColor.g, root.accentColor.b, 0.24) : "#1a0d11"
                                    border.width: 1; border.color: activeBand ? root.accentColor : root.borderCol
                                    Text {
                                        id: bandLbl
                                        anchors.centerIn: parent; text: modelData.tag
                                        font.family: "monospace"; font.pixelSize: 8; font.bold: activeBand
                                        color: activeBand ? root.textPrimary : root.textMuted
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: backend.updateSteering(affectCard.modelData.slug, affectCard.modelData.strength, modelData.l0, modelData.l1, affectCard.modelData.stream_mask)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── Live 3-Way (-1.0 / 0.0 / +1.0) Comparison Probe Panel ────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 168
            radius: root.cornerRadius
            color: root.panelBg
            border.width: 1; border.color: root.borderCol
            clip: true

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    TextField {
                        id: probePromptInput
                        Layout.fillWidth: true
                        implicitHeight: 28
                        topPadding: 3; bottomPadding: 3
                        font.family: "monospace"; font.pixelSize: 10
                        placeholderText: "Quick live -1 / 0 / +1 probe prompt..."
                        text: "Your tea spilled right before a video call. Two sentences."
                    }
                    Rectangle {
                        readonly property bool canProbe: backend.healthy && !backend.threeWayBusy && root.selectedSlug.length > 0
                        height: 28; width: 152; radius: Math.min(4, root.cornerRadius)
                        color: canProbe ? root.accentColor : "#251218"
                        Text {
                            anchors.centerIn: parent
                            font.family: "monospace"; font.pixelSize: 10; font.bold: true
                            color: parent.canProbe ? root.accentFg : root.textMuted
                            text: backend.threeWayBusy ? "PROBING -1/0/+1..."
                                : ("PROBE " + (root.selectedSlug || "AFFECT").toUpperCase())
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            enabled: parent.canProbe
                            onClicked: backend.runThreeWayProbe(root.selectedSlug, probePromptInput.text)
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    spacing: 8

                    Repeater {
                        model: [
                            { tag: "−1.0 OPPOSITE", col: "#fbbf24", body: backend.threeWayNeg },
                            { tag: "0.0 BASELINE",  col: "#c7a6ad", body: backend.threeWayNeu },
                            { tag: "+1.0 POSITIVE", col: "#34d399", body: backend.threeWayPos }
                        ]
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            radius: Math.min(4, root.cornerRadius)
                            color: root.cellBg
                            border.width: 1; border.color: root.borderCol
                            clip: true

                            ColumnLayout {
                                anchors.fill: parent
                                anchors.margins: 6
                                spacing: 3
                                Text {
                                    text: modelData.tag
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: modelData.col
                                }
                                ScrollView {
                                    Layout.fillWidth: true; Layout.fillHeight: true; clip: true
                                    TextArea {
                                        readOnly: true
                                        selectByMouse: true
                                        wrapMode: TextEdit.Wrap
                                        font.pixelSize: 11
                                        color: root.textPrimary
                                        background: Item {}
                                        text: modelData.body
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
