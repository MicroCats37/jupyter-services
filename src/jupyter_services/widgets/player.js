// Player: decodifica el frame binario y lo pinta en un Canvas.
//
// El frame llega como mensaje binario transitorio (no base64). Se mantiene una
// actualización en vuelo y una pendiente; la pendiente se reemplaza por la más
// reciente, así el navegador nunca se atrasa acumulando frames.

export default {
  render({ model, el }) {
    const root = document.createElement("div");
    root.classList.add("js-player");

    const canvas = document.createElement("canvas");
    canvas.classList.add("js-player__canvas");
    root.appendChild(canvas);

    const label = document.createElement("div");
    label.classList.add("js-player__meta");
    root.appendChild(label);

    el.appendChild(root);

    let closed = false;
    let inFlight = false;
    let pending = null;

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

    // The first Python update may happen before AnyWidget mounts this view.
    model.send({ kind: "ready" });

    return () => {
      closed = true;
      pending = null;
    };
  },
};
