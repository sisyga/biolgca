// Which past step the stage shows; null: the live view. Apart from history.js so that tools can end it.
import { signal } from '../../lib.js';

export const lookingBack = signal(null);
