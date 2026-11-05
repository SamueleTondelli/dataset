import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('train_fasttext',Path(__file__).with_name('train_fasttext.py'))
experiment = importlib.util.module_from_spec(spec); spec.loader.exec_module(experiment)


class FastTextTests(unittest.TestCase):
    def test_normalization_preserves_order_and_neutralizes_labels(self):
        text = experiment.normalize('È già qui!\n__label__word_salad\x00 </s>')
        self.assertEqual(text,'è già qui ! label word_salad eos')
        self.assertEqual(experiment.normalize(text),text)

    def fixture(self):
        refs = []; samples = []; labels = []
        for split in ('train','validation','test'):
            for name in experiment.CLASSES:
                key = split+name
                row = dict(doc_id=key,sample_id=key,split_group=key,split='train',
                           classifier_split=split,label=name,source='document')
                refs.append(row); labels.append(row.copy())
                samples.append(dict(original_id=key,sample_id=key,text=f'Un testo {key}.'))
        return refs,samples,labels

    def test_alignment_and_reserved_domain_rejection(self):
        refs,samples,labels = self.fixture()
        self.assertEqual(len(experiment.join_reference(refs,list(reversed(samples)),labels)),9)
        samples[0]['sample_id']='wrong'
        with self.assertRaisesRegex(ValueError,'Sample ID'):
            experiment.join_reference(refs,samples,labels)
        refs,samples,labels = self.fixture()
        refs[3]['split_group']=refs[0]['split_group'];labels[3]['split_group']=refs[0]['split_group']
        with self.assertRaisesRegex(ValueError,'domain leakage'):
            experiment.join_reference(refs,samples,labels)
        refs,samples,labels = self.fixture();labels[0]['split']='evaluation'
        with self.assertRaises(ValueError): experiment.join_reference(refs,samples,labels)

    def test_native_predictions_logits_reload_and_finite_training(self):
        refs,samples,labels = self.fixture()
        rows = experiment.join_reference(refs,samples,labels)
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(output=Path(directory),epochs=5,dim=8,bucket=1000)
            config=dict(wordNgrams=2,minn=3,maxn=5,lr=.3)
            model=experiment.fit(rows,config,args,42)
            texts=[r['normalized_text'] for r in rows]
            logits,p=experiment.logits_and_probabilities(model,texts)
            # List input avoids the upstream scalar NumPy-2 conversion bug.
            native_labels,native_p=model.predict(texts,k=3)
            native=np.zeros_like(p)
            for i,(names,values) in enumerate(zip(native_labels,native_p)):
                for name,value in zip(names,values):
                    native[i,experiment.CLASSES.index(name.removeprefix('__label__'))]=value
            np.testing.assert_allclose(p,native,atol=3e-5,rtol=0)
            np.testing.assert_array_equal(p.argmax(1),native.argmax(1))
            model.save_model(str(Path(directory)/'model.bin'))
            loaded=experiment.fasttext.load_model(str(Path(directory)/'model.bin'))
            np.testing.assert_allclose(experiment.logits_and_probabilities(loaded,texts)[0],logits,atol=0)
            # A larger dictionary catches partial-initialization failures that
            # can be hidden by fresh zero-filled allocations on tiny inputs.
            larger=[r | {'normalized_text':' '.join(f'parola{i}' for i in range(1000))}
                    for r in rows]
            repeated=experiment.fit(larger,config,args,42)
            self.assertTrue(np.isfinite(repeated.get_input_matrix()).all())


if __name__=='__main__': unittest.main()
