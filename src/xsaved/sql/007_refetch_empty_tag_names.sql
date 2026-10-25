-- 改名されたタグを、改名先を辿らずに空の別名で記録していた。空のものを tag-names で取り直す。
DELETE FROM tag_names WHERE names = '{}';
