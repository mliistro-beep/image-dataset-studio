# Image Dataset Studio — Copyright (C) 2026 Mauro Liistro
# SPDX-License-Identifier: AGPL-3.0-only
"""Albero dei tag group di Danbooru da omettere (scheda Progetto): un gruppo intero o singole sezioni.

I riferimenti sono quelli di danbooru.vocab.group_ref. Quelli che il vocabolario non conosce (progetto scritto con
un'altra versione dei dati) non si perdono: refs() li restituisce com'erano.
"""
from typing import Dict, Iterable, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem

from ..danbooru.vocab import TagGroup, TagSection, TagVocabulary, group_ref

_REF_ROLE = Qt.ItemDataRole.UserRole
_TOOLTIP_TAGS = 40


def _tooltip(tags: Tuple[str, ...]) -> str:
    shown = ", ".join(tags[:_TOOLTIP_TAGS])
    return shown + (" …" if len(tags) > _TOOLTIP_TAGS else "")


def _label(title: str, count: int) -> str:
    return f"{title} ({count})"


class TagGroupTree(QTreeWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self._unknown: List[str] = []
        self._updating = False
        self.itemChanged.connect(self._on_item_changed)

    def set_vocabulary(self, vocab: TagVocabulary, refs: Iterable[str]) -> None:
        self._updating = True
        self.clear()
        for group in vocab.groups:
            self.addTopLevelItem(self._group_item(group))
        self._updating = False
        self.set_refs(refs)

    def _group_item(self, group: TagGroup) -> QTreeWidgetItem:
        total = sum(len(s.tags) for s in group.sections)
        item = QTreeWidgetItem([_label(group.title, total)])
        item.setData(0, _REF_ROLE, group_ref(group))
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
        item.setCheckState(0, Qt.CheckState.Unchecked)
        # Un gruppo con una sola sezione senza titolo si sceglie solo per intero
        if len(group.sections) == 1 and not group.sections[0].title:
            item.setToolTip(0, _tooltip(group.sections[0].tags))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsAutoTristate)
            return item
        for section in group.sections:
            item.addChild(self._section_item(group, section))
        return item

    @staticmethod
    def _section_item(group: TagGroup, section: TagSection) -> QTreeWidgetItem:
        child = QTreeWidgetItem([_label(section.title or group.title, len(section.tags))])
        child.setData(0, _REF_ROLE, group_ref(group, section))
        child.setToolTip(0, _tooltip(section.tags))
        child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        child.setCheckState(0, Qt.CheckState.Unchecked)
        return child

    def _groups(self) -> List[QTreeWidgetItem]:
        items = (self.topLevelItem(i) for i in range(self.topLevelItemCount()))
        return [item for item in items if item is not None]

    @staticmethod
    def _children(item: QTreeWidgetItem) -> List[QTreeWidgetItem]:
        children = (item.child(j) for j in range(item.childCount()))
        return [child for child in children if child is not None]

    def _items_by_ref(self) -> Dict[str, QTreeWidgetItem]:
        found = {}
        for group in self._groups():
            found[group.data(0, _REF_ROLE)] = group
            for child in self._children(group):
                found[child.data(0, _REF_ROLE)] = child
        return found

    def set_refs(self, refs: Iterable[str]) -> None:
        """Spunta i gruppi e le sezioni indicati, senza emettere changed."""
        self._updating = True
        items = self._items_by_ref()
        for leaf in items.values():
            if leaf.childCount() == 0:
                leaf.setCheckState(0, Qt.CheckState.Unchecked)
        self._unknown = []
        for ref in refs:
            item: Optional[QTreeWidgetItem] = items.get(ref)
            if item is None:
                self._unknown.append(ref)
            elif item.childCount():
                for child in self._children(item):
                    child.setCheckState(0, Qt.CheckState.Checked)
            else:
                item.setCheckState(0, Qt.CheckState.Checked)
        self._updating = False

    def refs(self) -> Tuple[str, ...]:
        """Gruppo spuntato per intero → il gruppo; spuntato in parte → le sue sezioni spuntate."""
        result: List[str] = []
        for group in self._groups():
            state = group.checkState(0)
            if state == Qt.CheckState.Checked:
                result.append(group.data(0, _REF_ROLE))
            elif state == Qt.CheckState.PartiallyChecked:
                result += [child.data(0, _REF_ROLE) for child in self._children(group)
                           if child.checkState(0) == Qt.CheckState.Checked]
        return tuple(result + self._unknown)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if not self._updating:
            self.changed.emit()
