import unittest
import torch
from train import Model, Update, ns, probe, batches, select


class TrainingChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.model = Model(vocab=17, context=12, d=16, heads=2, layers=2)

    def test_causal(self):
        tokens = torch.randint(17, (4, 12))
        out = self.model(tokens)
        tokens[:, 6:] = (tokens[:, 6:]+1) % 17
        torch.testing.assert_close(self.model(tokens)[:, :6], out[:, :6], atol=0, rtol=0)

    def test_ns_svd(self):
        for shape in [(3, 5), (7, 4), (8, 8)]:
            z = torch.randn(*shape, dtype=torch.float64)
            u, s, vh = torch.linalg.svd(z, full_matrices=False)
            x = s / (s.norm()+1e-7)
            for i in range(1, 6):
                x = 3.4445*x - 4.775*x**3 + 2.0315*x**5
                torch.testing.assert_close(ns(z, i), (u*x) @ vh)
            self.assertEqual(ns(0*z, 5).norm(), 0.)

    def test_groups_and_update(self):
        hidden, aux = self.model.groups()
        self.assertEqual(len(hidden), 8)
        self.assertIs(hidden[0], self.model.blocks[0].qkv.weight)
        self.assertEqual(len(set(hidden+aux)), len(hidden)+len(aux))
        self.assertEqual(set(hidden+aux), set(self.model.parameters()))
        self.assertIn(self.model.head.weight, set(aux))
        self.assertIn(self.model.position, set(aux))
        self.assertIn(self.model.token.weight, set(aux))
        opt = Update(self.model, "NS4", .02, dict(beta=.95, decay=.01,
                     betas=(.9, .95), aux_lr=.003))
        self.model(torch.randint(17, (4, 12))).square().mean().backward()
        w = hidden[0]
        g = w.grad.clone()
        ref = w.detach()*(1-.02*.01) - .02*3**.5*ns(.0975*g, 4)
        opt.step()
        torch.testing.assert_close(w, ref, atol=2e-6, rtol=1e-5)
        self.assertEqual(probe(opt)["rank"], 16)
        torch.testing.assert_close(g, w.grad)

    def test_pairing_and_selection(self):
        b = batches(100, 5, 7, 10, 8)
        self.assertTrue(torch.equal(b, batches(100, 5, 7, 10, 8)))
        self.assertLess(int(b.max())+8, 100)
        self.assertEqual(select([dict(method=m, lr=lr, eval_loss=score)
                         for m, lr, score in [("NS4",1,2), ("NS4",2,1), ("NS5",1,1),
                                              ("NS5",2,3), ("AdamW",.1,1)]]),
                         {"NS4":1, "NS5":1, "AdamW":.1})


if __name__ == "__main__":
    unittest.main()
