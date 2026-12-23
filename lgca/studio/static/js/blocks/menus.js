// Context menu and tooltips of the workspace, reduced to what a rule needs and in our words.

export function registerMenus(Blockly) {
  const { ContextMenuRegistry, Msg, Tooltip } = Blockly, menu = ContextMenuRegistry.registry;
  for (const id of ['blockComment', 'blockInline', 'blockCollapseExpand', 'blockDisable', 'blockHelp', 'collapseWorkspace', 'expandWorkspace', 'commentDelete', 'commentDuplicate', 'commentCreate']) {
    if (menu.getItem(id)) menu.unregister(id);
  }
  Object.assign(Msg, {
    DUPLICATE_BLOCK: 'Duplicate', DELETE_BLOCK: 'Delete', DELETE_X_BLOCKS: 'Delete %1 blocks', UNDO: 'Undo', REDO: 'Redo',
    CLEAN_UP: 'Tidy up', DELETE_ALL_BLOCKS: 'Delete all %1 blocks?',
  });
  if (menu.getItem('workspaceDelete')) menu.unregister('workspaceDelete');

  Tooltip.setCustomTooltip((div, element) => {
    const [text, example] = Tooltip.getTooltipOfObject(element).split('\u0000');
    div.replaceChildren();
    div.append(Object.assign(document.createElement('p'), { textContent: text }));
    if (example) div.append(Object.assign(document.createElement('p'), { className: 'example', textContent: example }));
  });
}
