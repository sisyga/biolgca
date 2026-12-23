// The designs of the window. Their colours are in css/tokens.css and css/themes.css, as `[data-theme="..."]`.
// `centre`: the design of the lattice and the deck below it. The lattice is a dark field even between light
// panels, except where a design has `paper`: there the cells are painted on its sheet. `field`: colour of the dark field.
export const THEMES = [
  { name: 'light', label: 'Studio light', group: 'Studio', centre: 'dark', field: '#070d12' },
  { name: 'dark', label: 'Studio dark', group: 'Studio', dark: true, field: '#070d12' },
  { name: 'atelier', label: 'Atelier', group: 'Painted', paper: true, field: '#1b1613', note: 'Pigments on warm paper' },
  { name: 'nocturne', label: 'Nocturne', group: 'Painted', dark: true, field: '#17131a', note: 'Chalk on a night sky' },
  { name: 'darcula', label: 'Darcula', group: 'From editors', dark: true, field: '#1e1f21' },
  { name: 'vscode-dark', label: 'VS Code dark', group: 'From editors', dark: true, field: '#141414' },
  { name: 'vscode-light', label: 'VS Code light', group: 'From editors', centre: 'vscode-dark', field: '#141414' },
  { name: 'monokai', label: 'Monokai', group: 'From editors', dark: true, field: '#191a16' },
  { name: 'nord', label: 'Nord', group: 'From editors', dark: true, field: '#1f242e' },
  { name: 'solarized-dark', label: 'Solarized dark', group: 'From editors', dark: true, field: '#001f27' },
  { name: 'solarized-light', label: 'Solarized light', group: 'From editors', centre: 'solarized-dark', field: '#001f27' },
];
/** The design of this name; an unknown one, from a newer version, is the light one. */
export const themeOf = (name) => THEMES.find((theme) => theme.name === name) ?? THEMES[0];
/** The design that the key T changes to: from dark to light and back, within the family where it has both. */
export function counterpart(name) {
  const now = themeOf(name), family = (theme) => (theme.group === 'From editors' ? theme.name.split('-')[0] : theme.group);
  const others = THEMES.filter((theme) => !!theme.dark !== !!now.dark);
  return (others.find((theme) => family(theme) === family(now)) ?? others.find((theme) => theme.group === 'Studio')).name;
}
