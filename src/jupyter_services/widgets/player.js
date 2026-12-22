// Player: decodifica el frame binario y lo pinta en un Canvas.
//
// El frame llega como mensaje binario transitorio (no base64). Se mantiene una
// actualización en vuelo y una pendiente; la pendiente se reemplaza por la más
// reciente, así el navegador nunca se atrasa acumulando frames.
//
// Sobre la imagen se apila un segundo Canvas transparente que dibuja los
// rectángulos de calibración y, cuando ``selectable`` está activo, captura un
// arrastre del puntero y lo reporta en coordenadas de la imagen origen.

export default {
  render({ model, el }) {
    const root = document.createElement("div");
    root.classList.add("js-player");

    const stage = document.createElement("div");
    stage.classList.add("js-player__stage");

    const canvas = document.createElement("canvas");
    canvas.classList.add("js-player__canvas");
    stage.appendChild(canvas);

    const overlay = document.createElement("canvas");
    overlay.classList.add("js-player__overlay");
    stage.appendChild(overlay);

    root.appendChild(stage);

    const label = document.createElement("div");
    label.classList.add("js-player__meta");
    root.appendChild(label);

    el.appendChild(root);

    let closed = false;
    let inFlight = false;
    let pending = null;
    let drag = null;

    function overlays() {
      const value = model.get("overlays");
      return Array.isArray(value) ? value : [];
    }

    function paintOverlays() {
      const ctx = overlay.getContext("2d");
      ctx.clearRect(0, 0, overlay.width, overlay.height);

      for (const rect of overlays()) {
        if (!rect || rect.length < 4) continue;
        const [x1, y1, x2, y2] = rect.slice(0, 4).map(Number);
        if (![x1, y1, x2, y2].every(Number.isFinite)) continue;
        const color = rect.color || "#00d0ff";
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = rect.selected ? 3 : 1.5;
        if (rect.selected) {
          ctx.setLineDash([]);
        } else {
          ctx.setLineDash([6, 4]);
        }
        ctx.strokeRect(x1, y1, Math.max(x2 - x1, 1), Math.max(y2 - y1, 1));
        if (rect.label) {
          ctx.font = "12px sans-serif";
          ctx.fillStyle = color;
          ctx.fillText(String(rect.label), x1 + 4, Math.max(y1 - 4, 12));
        }
        ctx.restore();
      }

      if (drag && drag.current) {
        ctx.save();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(
          Math.min(drag.start[0], drag.current[0]),
          Math.min(drag.start[1], drag.current[1]),
          Math.abs(drag.current[0] - drag.start[0]),
          Math.abs(drag.current[1] - drag.start[1]),
        );
        ctx.restore();
      }
    }

    function syncStageSize() {
      if (overlay.width !== canvas.width || overlay.height !== canvas.height) {
        overlay.width = canvas.width;
        overlay.height = canvas.height;
      }
    }

    async function draw(bytes, codec) {
      const type = codec === "png" ? "image/png" : "image/jpeg";
      const blob = new Blob([bytes], { type });
      const bitmap = await createImageBitmap(blob);
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      if (bitmap.close) {
        bitmap.close();
      }
      syncStageSize();
      paintOverlays();
    }

    function formatMeta(meta) {
      const parts = [];
      if (meta.frame_id !== undefined) parts.push(`frame ${meta.frame_id}`);
      if (meta.stream_epoch !== undefined) parts.push(`epoch ${meta.stream_epoch}`);
      if (meta.config_version !== undefined) parts.push(`cfg v${meta.config_version}`);
      if (meta.pts_ms !== undefined) parts.push(`${meta.pts_ms} ms`);
      return parts.join(" · ");
    }

    async function pump() {
      if (inFlight) return;
      inFlight = true;
      while (pending && !closed) {
        const { bytes, codec, meta } = pending;
        pending = null;
        try {
          await draw(bytes, codec);
          label.textContent = formatMeta(meta);
        } catch (error) {
          label.textContent = `error al decodificar: ${error}`;
        }
      }
      inFlight = false;
    }

    function toSourcePoint(event) {
      const box = overlay.getBoundingClientRect();
      const width = Math.max(overlay.width, 1);
      const height = Math.max(overlay.height, 1);
      const scaleX = width / Math.max(box.width, 1);
      const scaleY = height / Math.max(box.height, 1);
      const x = (event.clientX - box.left) * scaleX;
      const y = (event.clientY - box.top) * scaleY;
      return [
        Math.min(Math.max(x, 0), width),
        Math.min(Math.max(y, 0), height),
      ];
    }

    function normalizeRect(start, end) {
      const x1 = Math.round(Math.min(start[0], end[0]));
      const y1 = Math.round(Math.min(start[1], end[1]));
      const x2 = Math.round(Math.max(start[0], end[0]));
      const y2 = Math.round(Math.max(start[1], end[1]));
      return [x1, y1, x2, y2];
    }

    function onPointerDown(event) {
      if (closed || !model.get("selectable")) return;
      event.preventDefault();
      drag = { start: toSourcePoint(event), current: null };
      if (overlay.setPointerCapture) {
        try {
          overlay.setPointerCapture(event.pointerId);
        } catch (error) {
          /* puntero sintético: seguimos sin captura */
        }
      }
      paintOverlays();
    }

    function onPointerMove(event) {
      if (!drag) return;
      drag.current = toSourcePoint(event);
      paintOverlays();
    }

    function onPointerUp(event) {
      if (!drag) return;
      const end = toSourcePoint(event);
      const rect = normalizeRect(drag.start, end);
      drag = null;
      paintOverlays();
      if (rect[2] - rect[0] < 2 || rect[3] - rect[1] < 2) return;
      model.send({ kind: "selection", rect });
    }

    function onPointerCancel() {
      drag = null;
      paintOverlays();
    }

    function syncSelectable() {
      const enabled = Boolean(model.get("selectable"));
      overlay.style.pointerEvents = enabled ? "auto" : "none";
      overlay.style.cursor = enabled ? "crosshair" : "default";
      if (!enabled) {
        drag = null;
      }
      paintOverlays();
    }

    overlay.addEventListener("pointerdown", onPointerDown);
    overlay.addEventListener("pointermove", onPointerMove);
    overlay.addEventListener("pointerup", onPointerUp);
    overlay.addEventListener("pointercancel", onPointerCancel);

    const onOverlays = () => paintOverlays();
    const onSelectable = () => syncSelectable();
    model.on("change:overlays", onOverlays);
    model.on("change:selectable", onSelectable);

    model.on("msg:custom", (msg, buffers) => {
      if (closed) return;

      if (msg.kind === "close") {
        closed = true;
        root.remove();
        return;
      }

      if (msg.kind === "frame" && buffers && buffers.length > 0) {
        pending = { bytes: buffers[0], codec: msg.codec, meta: msg.meta || {} };
        void pump();
      }
    });

    syncSelectable();

    // The first Python update may happen before AnyWidget mounts this view.
    model.send({ kind: "ready" });

    return () => {
      closed = true;
      pending = null;
      drag = null;
      overlay.removeEventListener("pointerdown", onPointerDown);
      overlay.removeEventListener("pointermove", onPointerMove);
      overlay.removeEventListener("pointerup", onPointerUp);
      overlay.removeEventListener("pointercancel", onPointerCancel);
      model.off("change:overlays", onOverlays);
      model.off("change:selectable", onSelectable);
    };
  },
};
