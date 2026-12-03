(host) => {
    "use strict";
    const make = Object.create;
    const freeze = Object.freeze;
    const define = Object.defineProperties;
    const isArray = Array.isArray;
    const isInteger = Number.isInteger;
    const string = String;
    const match = Function.call.bind(RegExp.prototype.exec);
    const slice = Function.call.bind(Array.prototype.slice);
    const apply = Reflect.apply;
    const Type = TypeError;
    const Range = RangeError;
    const translation = /^translateX\((-?[0-9]+)px\)$/;
    const elements = make(null);
    const listeners = make(null);
    const frames = make(null);
    let activeListeners = 0;
    let scheduled = [];
    let nextFrame = 1;
    let now = 0;

    function keyframe(frame) {
        const x = match(translation, string(frame.transform));
        if (x === null) {
            throw new Type("Use translateX with an integer pixel value");
        }
        return [+x[1], frame.opacity === undefined ? 1 : +frame.opacity];
    }

    function animate(handle, keyframes, options) {
        if (!isArray(keyframes) || keyframes.length !== 2) {
            throw new Type("Two animation keyframes are required");
        }
        const duration = typeof options === "number" ? options : options?.duration;
        if (!isInteger(duration) || duration < 1 || duration > 60000 ||
            (options?.easing !== undefined && options.easing !== "linear") ||
            (options?.fill !== undefined && options.fill !== "forwards")) {
            throw new Range("Use a bounded duration, linear easing and forwards fill");
        }
        const a = keyframe(keyframes[0]);
        const b = keyframe(keyframes[1]);
        if (!isInteger(a[0]) || !isInteger(b[0]) || a[0] < -4096 || a[0] > 4096 ||
            b[0] < -4096 || b[0] > 4096) {
            throw new Range("Animation displacement exceeds the layer bounds");
        }
        host.animate(handle, duration, a[0], b[0], a[1], b[1]);
    }

    function element(handle) {
        if (handle === undefined || handle === null) {
            return null;
        }
        if (elements[handle] !== undefined) {
            return elements[handle];
        }
        const style = freeze({
            set width(value) { host.style(handle, "width", string(value)); },
            set height(value) { host.style(handle, "height", string(value)); },
            setProperty(name, value) { host.style(handle, string(name), string(value)); },
        });
        const classList = freeze({
            add(token) { host.klass(handle, string(token), "add"); },
            remove(token) { host.klass(handle, string(token), "remove"); },
            contains(token) { return host.klass(handle, string(token), "contains"); },
        });
        const events = [];
        listeners[handle] = events;
        const node = freeze({
            style,
            classList,
            get textContent() { return host.text(handle); },
            set textContent(value) { host.setText(handle, value === null ? "" : string(value)); },
            addEventListener(type, callback) {
                if (type !== "click" || typeof callback !== "function") {
                    throw new Type("Only click listeners are supported");
                }
                for (let i = 0; i < events.length; ++i) {
                    if (events[i] === callback) return;
                }
                if (activeListeners >= 256) throw new Range("Click listener limit reached");
                events[events.length] = callback;
                ++activeListeners;
            },
            animate(keyframes, options) { animate(handle, keyframes, options); },
        });
        elements[handle] = node;
        return node;
    }

    const document = freeze({
        getElementById(id) { return element(host.findId(string(id))); },
        querySelector(selector) { return element(host.query(string(selector))); },
    });

    function requestAnimationFrame(callback) {
        if (typeof callback !== "function") throw new Type("Expected a frame callback");
        if (scheduled.length >= 128 || nextFrame > 0x7fffffff) {
            throw new Range("Animation frame queue limit reached");
        }
        const id = nextFrame++;
        frames[id] = callback;
        scheduled[scheduled.length] = id;
        return id;
    }

    function cancelAnimationFrame(id) {
        if (isInteger(id)) delete frames[id];
    }

    // The local VM exposes only host functions supplied here. Blocking
    // concurrency primitives are also removed before document code runs.
    delete globalThis.Atomics;
    delete globalThis.SharedArrayBuffer;
    define(globalThis, {
        document: { value: document },
        window: { value: globalThis },
        performance: { value: freeze({ now: () => now }) },
        requestAnimationFrame: { value: requestAnimationFrame },
        cancelAnimationFrame: { value: cancelAnimationFrame },
    });

    return freeze({
        click(handle, timestamp) {
            now = timestamp;
            const node = element(handle);
            const event = freeze({ type: "click", target: node, currentTarget: node, timeStamp: now });
            const callbacks = slice(listeners[handle]);
            for (let i = 0; i < callbacks.length; ++i) {
                apply(callbacks[i], node, [event]);
            }
        },
        frame(timestamp) {
            now = timestamp;
            const callbacks = scheduled;
            scheduled = [];
            for (let i = 0; i < callbacks.length; ++i) {
                const id = callbacks[i];
                const callback = frames[id];
                if (callback !== undefined) {
                    delete frames[id];
                    callback(now);
                }
            }
        },
        needsFrame() {
            for (let i = 0; i < scheduled.length; ++i) {
                if (frames[scheduled[i]] !== undefined) return true;
            }
            return false;
        },
    });
}
