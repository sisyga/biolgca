// The view library, imported from one place.
import { h, Fragment, render, createRef, createContext, createPortal } from 'preact';
import htm from 'htm';

export { h, Fragment, render, createRef, createContext, createPortal };
export { useState, useEffect, useLayoutEffect, useRef, useMemo, useCallback, useContext, useId, useErrorBoundary } from 'preact/hooks';
export { signal, computed, effect, batch, untracked, useSignal, useComputed, useSignalEffect } from '@preact/signals';
export const html = htm.bind(h);
