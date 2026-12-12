"""외부 데이터/가중치 다운로드 없이 교사용 코드와 학생용 뼈대를 검사합니다."""
import json, unittest
from pathlib import Path
import torch
from instructor import solutions
from waste_lab import exercises
from waste_lab.common import ARCHITECTURES, build_model, ROOT
from waste_lab.check import checks


class WorkshopTests(unittest.TestCase):
    def test_reference_answers(self):
        self.assertEqual(checks(solutions, advanced=True), 0)

    def test_default_implementation_is_student_code(self):
        from waste_lab.common import exercises as get_implementation
        self.assertIs(get_implementation(False), exercises)
        self.assertIs(get_implementation(True), solutions)

    def test_four_backbones_shapes_and_freezing(self):
        torch.set_num_threads(2)
        for name in ['mobilenet', 'efficientnet', 'mobilevit', 'deit']:
            with self.subTest(name=name):
                m, _ = build_model(name, solutions, pretrained=False)
                m.train()
                self.assertFalse(m.backbone.training)
                self.assertTrue(all(not p.requires_grad for p in m.backbone.parameters()))
                with torch.no_grad():
                    self.assertEqual(m(torch.randn(1, 3, 224, 224)).shape, (1, 6))

    def test_split_and_notebook(self):
        s = json.loads((ROOT / 'data/split.json').read_text())
        groups = [set(s['indices'][k]) for k in ['train', 'val', 'test']]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(len(set.union(*groups)), len(s['rows']))
        nb = json.loads((ROOT / 'notebooks/01_workshop.ipynb').read_text())
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                if not source.startswith(('%', '!')):
                    compile(source, '<notebook>', 'exec')


if __name__ == '__main__':
    unittest.main()
