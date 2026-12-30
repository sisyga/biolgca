"""The graphics card: buffers, shaders and nothing about lattices. Through ``wgpu`` or, in Pyodide, through the browser."""

from __future__ import annotations

import importlib.util
import math
import sys
import time

import numpy as np

from .translate import UnsupportedError

__all__ = ["CardLostError", "card", "reason_against", "reason_not_to"]

_STORAGE, _COPY_FROM, _COPY_TO, _COMPUTE = 0x80, 0x4, 0x8, 0x4  # flags of WebGPU
_KINDS = ("storage", "storage", "read-only-storage", "storage", "storage")  # data, clock, params, failed, table
_LARGE = 2 ** 24  # bytes of a buffer for which there may be no room
_CARDS, _MISSING = [], []  # the card, or why there is none


class CardLostError(RuntimeError):
    """The graphics card does not answer any more: what it held is gone."""

    refusal = "it stopped working; start again to try it once more"

    def __init__(self, error):
        super().__init__(f"the graphics card stopped working ({str(error).splitlines()[0] if str(error) else type(error).__name__})")
        _MISSING[:] = [self.refusal]
        _CARDS.clear()


def _no_room(size):
    return UnsupportedError(f"a model that needs {size / 1e9:.1f} GB in one piece, more than it has free")


def _too_slow(limit):
    return UnsupportedError(f"its driver takes more than {limit:g} seconds to translate the rules of this model")


def card():
    """The graphics card, the same one for all models; raises ``UnsupportedError`` without one."""
    if _MISSING:
        raise UnsupportedError(_MISSING[0])
    if not _CARDS:
        _CARDS.append(_Browser() if sys.platform == "emscripten" else _Wgpu())
    return _CARDS[0]


def reason_against() -> str | None:
    """Why there can be no graphics card here, as far as this shows without asking for it; else None."""
    if sys.platform != "emscripten":
        return None if importlib.util.find_spec("wgpu") else "the package wgpu is not installed"
    import js

    if not getattr(js.navigator, "gpu", None):
        return "this browser does not give access to the graphics card"
    # what run_sync needs; it also has to be called from a task, or from code that JavaScript waits for
    return None if hasattr(js.WebAssembly, "Suspending") else "this browser cannot make Python wait for the graphics card"


def reason_not_to() -> str | None:
    """Why nobody would take the graphics card without being asked to: there is none, or the processor plays its part. Asks for
    the card, unlike :func:`reason_against`."""
    if (reason := reason_against()) is None and not _CARDS and not _MISSING:
        try:
            card()
        except UnsupportedError as error:
            _MISSING[:] = [str(error)]
        except Exception as error:  # noqa: BLE001 - whatever a driver raises
            _MISSING[:] = [f"no graphics card answers ({type(error).__name__})"]
    if reason or _MISSING:
        return reason or _MISSING[0]
    return "the graphics card is only emulated by the processor" if _CARDS[0].emulated else None


class _Wgpu:
    """The card of this computer, through Vulkan, Metal or Direct3D 12."""

    def __init__(self):
        try:
            import wgpu
        except ImportError:
            raise UnsupportedError("the package wgpu is not installed") from None
        try:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        except Exception as error:  # noqa: BLE001 - whatever a driver raises
            raise UnsupportedError(f"no graphics card was found ({error})") from None
        if adapter is None:
            raise UnsupportedError("no graphics card was found")
        names = ("max-buffer-size", "max-storage-buffer-binding-size")
        self.device = adapter.request_device_sync(required_limits={name: adapter.limits[name] for name in names})
        self.largest = min(self.device.limits[name] for name in names)  # bytes of one buffer
        self.name, self.emulated = adapter.info["device"], adapter.info["adapter_type"] == "CPU"
        self.group = self.device.create_bind_group_layout(entries=[
            {"binding": k, "visibility": _COMPUTE, "buffer": {"type": kind}} for k, kind in enumerate(_KINDS)])
        self.layout = self.device.create_pipeline_layout(bind_group_layouts=[self.group])
        self.known = {}  # text of a shader -> pipeline

    def buffer(self, size):
        try:
            return self.device.create_buffer(size=size, usage=_STORAGE | _COPY_FROM | _COPY_TO)
        except Exception as error:
            if size < _LARGE:
                raise CardLostError(error) from error
            raise _no_room(size) from None

    def write(self, buffer, at, words):
        self.device.queue.write_buffer(buffer, at, words)

    def read(self, buffer, at, size):
        try:
            return np.frombuffer(self.device.queue.read_buffer(buffer, at, size), dtype=np.uint32)
        except Exception as error:
            raise CardLostError(error) from error

    def read_all(self, *ranges):
        """Several (buffer, place, size) at once."""
        return [self.read(*own) for own in ranges]

    def copy(self, source, target, *pieces):
        """``pieces``: (place in the source, place in the target, size)."""
        encoder = self.device.create_command_encoder()
        for at, to, size in pieces:
            encoder.copy_buffer_to_buffer(source, at, target, to, size)
        self.device.queue.submit([encoder.finish()])

    def pipelines(self, codes, limit=math.inf):
        """The shaders of these texts, ready to run. ``UnsupportedError`` if that takes more than ``limit`` seconds."""
        end = time.monotonic() + limit
        for code in codes:
            if code not in self.known:
                if time.monotonic() > end:
                    raise _too_slow(limit)
                module = self.device.create_shader_module(code=code)
                self.known[code] = self.device.create_compute_pipeline(
                    layout=self.layout, compute={"module": module, "entry_point": "main"})
        made = [self.known.pop(code) for code in codes]
        self.known.update(zip(codes, made))  # the last ones asked for are kept
        for code in list(self.known)[:max(0, len(self.known) - 1000)]:
            del self.known[code]
        return made

    def bind(self, *buffers):
        return self.device.create_bind_group(layout=self.group, entries=[
            {"binding": k, "resource": {"buffer": own}} for k, own in enumerate(buffers)])

    def run(self, pipelines, bound, times):
        """``pipelines``: (pipeline, groups in x, groups in y), one after the other, all of them ``times`` times."""
        encoder = self.device.create_command_encoder()
        work = encoder.begin_compute_pass()
        work.set_bind_group(0, bound)
        for _ in range(times):
            for pipeline, wide, high in pipelines:
                work.set_pipeline(pipeline)
                work.dispatch_workgroups(wide, high)
        work.end()
        self.device.queue.submit([encoder.finish()])


_SCRIPT = """
(device, kinds) => {
  const group = device.createBindGroupLayout({entries: kinds.map((type, binding) => ({binding, visibility: 4, buffer: {type}}))});
  const layout = device.createPipelineLayout({bindGroupLayouts: [group]});
  const known = new Map();   // code -> when it was asked for, promise of the pipeline
  return {
    device,
    async buffer(size, usage, large) {
      if (size < large) return device.createBuffer({size, usage});
      device.pushErrorScope("out-of-memory");
      let made; try { made = device.createBuffer({size, usage}); } catch { made = null; }
      const full = await device.popErrorScope();
      if (full) made?.destroy();
      return full ? null : made;
    },
    write: (buffer, at, words) => { const view = words.getBuffer(); device.queue.writeBuffer(buffer, at, view.data); view.release(); },
    async read(words, ...ranges) {   // buffer, at, size, buffer, at, size, ...
      let size = 0; for (let k = 2; k < ranges.length; k += 3) size += ranges[k];
      const out = device.createBuffer({size, usage: 9});
      const encoder = device.createCommandEncoder();
      for (let k = 0, to = 0; k < ranges.length; to += ranges[k + 2], k += 3) encoder.copyBufferToBuffer(ranges[k], ranges[k + 1], out, to, ranges[k + 2]);
      device.queue.submit([encoder.finish()]);
      await out.mapAsync(1);
      const view = words.getBuffer();
      view.data.set(new Uint8Array(out.getMappedRange()));
      view.release();
      out.destroy();
    },
    copy(source, target, ...pieces) {   // from, to, size, from, to, size, ...
      const encoder = device.createCommandEncoder();
      for (let k = 0; k < pieces.length; k += 3) encoder.copyBufferToBuffer(source, pieces[k], target, pieces[k + 1], pieces[k + 2]);
      device.queue.submit([encoder.finish()]);
    },
    async pipelines(limit, ...texts) {   // all at once; null if one of them is not ready `limit` ms after it was first asked for
      const codes = texts.map((text) => {
        const bytes = text.getBuffer(), code = new TextDecoder().decode(bytes.data.slice());
        bytes.release();
        return code;
      });
      const now = performance.now();
      for (const code of codes) {
        const own = known.get(code) ?? {since: now, made: this.translate(code)};
        own.made.then(() => { own.since = Infinity; }, () => known.delete(code));
        known.delete(code); known.set(code, own);   // the last ones asked for are kept
      }
      const asked = codes.map((code) => known.get(code)), since = Math.min(...asked.map((own) => own.since));
      while (known.size > 1000) known.delete(known.keys().next().value);
      const all = Promise.all(asked.map((own) => own.made));
      if (limit === Infinity || since === Infinity) return all;
      let clock;
      const late = new Promise((resolve) => { clock = setTimeout(resolve, Math.max(since + limit - now, 100), null); });
      return Promise.race([all, late]).finally(() => clearTimeout(clock));
    },
    async translate(code) {
      const module = device.createShaderModule({code});
      try {
        return await device.createComputePipelineAsync({layout, compute: {module, entryPoint: "main"}});
      } catch (error) {
        const { messages } = await module.getCompilationInfo(), lines = code.split("\\n");
        throw new Error(messages.map((own) => `${own.message}: ${lines[own.lineNum - 1]}`).join("; ") || error.message);
      }
    },
    bind: (...buffers) => device.createBindGroup({layout: group, entries: buffers.map((buffer, binding) => ({binding, resource: {buffer}}))}),
    run(pipelines, groups, bound, times) {
      const encoder = device.createCommandEncoder(), work = encoder.beginComputePass();
      work.setBindGroup(0, bound);
      for (let k = 0; k < times; k++) {
        for (let own = 0; own < pipelines.length; own++) {
          work.setPipeline(pipelines[own]);
          work.dispatchWorkgroups(groups[2 * own], groups[2 * own + 1]);
        }
      }
      work.end();
      device.queue.submit([encoder.finish()]);
    }
  };
}
"""


class _Browser:
    """The card as the browser gives it to Pyodide. Python waits for it, which needs WebAssembly's stack switching."""

    def __init__(self):
        import js
        from pyodide.code import run_js
        from pyodide.ffi import run_sync, to_js

        self.wait, self.to_js = run_sync, to_js
        if reason := reason_against():
            raise UnsupportedError(reason)
        adapter = run_sync(js.navigator.gpu.requestAdapter(self._object(powerPreference="high-performance")))
        if not adapter:
            raise UnsupportedError("no graphics card was found")
        names = ("maxBufferSize", "maxStorageBufferBindingSize")
        limits = {name: getattr(adapter.limits, name) for name in names}
        device = run_sync(adapter.requestDevice(self._object(requiredLimits=limits)))
        self.largest = min(limits.values())
        self.name = adapter.info.description or f"{adapter.info.vendor} {adapter.info.architecture}".strip() or "graphics card"
        kinds = f"{self.name} {getattr(adapter.info, 'device', '')}".lower()
        self.emulated = any(getattr(place, "isFallbackAdapter", False) for place in (adapter, adapter.info)) or any(
            word in kinds for word in ("swiftshader", "llvmpipe", "lavapipe", "basic render"))
        self.own = run_js(_SCRIPT)(device, to_js(_KINDS))

    def _object(self, **values):
        import js

        return self.to_js(values, dict_converter=js.Object.fromEntries)

    def buffer(self, size):
        made = self.wait(self.own.buffer(size, _STORAGE | _COPY_FROM | _COPY_TO, _LARGE))
        if not made:
            raise _no_room(size)
        return made

    def write(self, buffer, at, words):
        self.own.write(buffer, at, np.ascontiguousarray(words).view(np.uint8).ravel())

    def read(self, buffer, at, size):
        return self.read_all((buffer, at, size))[0]

    def read_all(self, *ranges):
        """Several (buffer, place, size) at once, which takes one round trip."""
        ends = np.cumsum([size for _, _, size in ranges])
        words = np.empty(int(ends[-1]), dtype=np.uint8)
        try:
            self.wait(self.own.read(words, *(part for own in ranges for part in own)))
        except Exception as error:
            raise CardLostError(error) from error
        return [own.view(np.uint32) for own in np.split(words, ends[:-1])]

    def copy(self, source, target, *pieces):
        self.own.copy(source, target, *(part for own in pieces for part in own))

    def pipelines(self, codes, limit=math.inf):
        made = self.wait(self.own.pipelines(1000 * limit, *(code.encode() for code in codes)))  # views only, see browser/worker.js
        if not made:
            raise _too_slow(limit)
        return list(made)

    def bind(self, *buffers):
        return self.own.bind(*buffers)

    def run(self, pipelines, bound, times):
        self.own.run(self.to_js([own[0] for own in pipelines]), self.to_js([n for own in pipelines for n in own[1:]]), bound, times)
