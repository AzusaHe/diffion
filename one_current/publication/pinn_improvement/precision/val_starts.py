from experiment import *
import torch
sys.path.insert(0,str(BENCH))
from trained_models.inference import load_checkpoint

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with np.load(INDEX) as z:
        sel=z["split"]=="val"
        ids,j,io=[z[key][sel] for key in ("ids","chosen","iota")]
    movies=[]
    for i,mid in enumerate(ids):
        path,=NOISE.glob(f'*/samples/material_{mid:06d}.npz')
        with np.load(path) as z:
            np.testing.assert_array_equal(z["noise_seed"],[20261124,290,mid])
            np.testing.assert_array_equal(z["iota"][j[i]],io[i])
            movies.append((z["concentration_nd"][j[i]],np.tile(z["tau"],(3,1)),z["valid_time_mask"][j[i]]))
    yy,tt,masks=map(np.stack,zip(*movies))
    inputs=dict(ids=ids,current_indices=j)
    for k in (1,3):
        leaf=BENCH/f"trained_models/grid_290x151/gaussian_noisy/{k}_current/seed_0/fno"
        model=load_checkpoint(leaf).to("cuda").eval()
        arr=[]
        for start in range(0,len(ids),32):
            arr.append(model(*[x[start:start+32,:k] for x in (yy,tt,io,masks)]).cpu().numpy())
        pred=np.vstack(arr)
        np.testing.assert_allclose(pred[:8],np.load(STARTS)[f"theta{k}"],atol=5e-5,rtol=0)
        inputs[f"theta{k}"]=pred
        inputs[f"hash{k}"]=sha(leaf/"best.pt")
        print(k,pred.shape)
    np.savez(HERE/'validation.npz',**inputs)

if __name__=="__main__":main()
