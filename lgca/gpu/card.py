"""The graphics card: buffers, shaders and nothing about lattices. Through ``wgpu`` or, in Pyodide, through the browser."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np

from .translate import UnsupportedError

__all__ = ["card", "reason_against"]

_STORAGE, _COPY_FROM, _COPY_TO, _COMPUTE = 0x80, 0x4, 0x8, 0x4  # flags of WebGPU
_KINDS = ("storage", "storage", "read-only-storage", "storage", "storage")  # data, clock, params, failed, table
_CARDS = []


def card():
    """The graphics card, the same one for all models; raises ``UnsupportedError`` without one."""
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
        self.name = adapter.info["device"]
        self.group = self.device.create_bind_group_layout(entries=[
            {"binding": k, "visibility": _COMPUTE, "buffer": {"type": kind}} for k, kind in enumerate(_KINDS)])
        self.layout = self.device.create_pipeline_layout(bind_group_layouts=[self.group])

    def buffer(self, size):
        return self.device.create_buffer(size=size, usage=_STORAGE | _COPY_FROM | _COPY_TO)

    def write(self, buffer, at, words):
        self.device.queue.write_buffer(buffer, at, words)

    def read(self, buffer, at, size):
        return np.frombuffer(self.device.queue.read_buffer(buffer, at, size), dtype=np.uint32)

    def read_all(self, *ranges):
        """Several (buffer, place, size) at once."""
        return [self.read(*own) for own in ranges]

    def copy(self, source, target, *pieces):
        """``pieces``: (place in the source, place in the target, size)."""
        encoder = self.device.create_command_encoder()
        for at, to, size in pieces:
            encoder.copy_buffer_to_buffer(source, at, target, to, size)
        self.device.queue.submit([encoder.finish()])

    def pipeline(self, code):
        module = self.device.create_shader_module(code=code)
        return self.device.create_compute_pipeline(layout=self.layout, compute={"module": module, "entry_point": "main"})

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
  return {
    buffer: (size, usage) => device.createBuffer({size, usage}),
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
    async pipeline(text) {
      const bytes = text.getBuffer(), code = new TextDecoder().decode(bytes.data.slice());
      bytes.release();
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
        self.own = run_js(_SCRIPT)(device, to_js(_KINDS))

    def _object(self, **values):
        import js

        return self.to_js(values, dict_converter=js.Object.fromEntries)

    def buffer(self, size):
        return self.own.buffer(size, _STORAGE | _COPY_FROM | _COPY_TO)

    def write(self, buffer, at, words):
        self.own.write(buffer, at, np.ascontiguousarray(words).view(np.uint8).ravel())

    def read(self, buffer, at, size):
        return self.read_all((buffer, at, size))[0]

    def read_all(self, *ranges):
        """Several (buffer, place, size) at once, which takes one round trip."""
        ends = np.cumsum([size for _, _, size in ranges])
        words = np.empty(int(ends[-1]), dtype=np.uint8)
        self.wait(self.own.read(words, *(part for own in ranges for part in own)))
        return [own.view(np.uint32) for own in np.split(words, ends[:-1])]

    def copy(self, source, target, *pieces):
        self.own.copy(source, target, *(part for own in pieces for part in own))

    def pipeline(self, code):
        return self.wait(self.own.pipeline(code.encode()))  # views only, see browser/worker.js

    def bind(self, *buffers):
        return self.own.bind(*buffers)

    def run(self, pipelines, bound, times):
        self.own.run(self.to_js([own[0] for own in pipelines]), self.to_js([n for own in pipelines for n in own[1:]]), bound, times)
