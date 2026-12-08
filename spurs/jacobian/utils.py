# Categorical Jacobian adapted from ColabBio; see THIRD_PARTY.md.
import numpy as np
import torch
from tqdm import tqdm


def get_categorical_jacobian(seq, model, alphabet, device, layer=None, fast=False):
  # ∂in/∂out
  x, ln = alphabet.get_batch_converter()([("seq", seq)])[-1], len(seq)
  with torch.no_grad():
    if layer is None:
      f = lambda x: model(x)["logits"][..., 1:(ln+1), 4:24].detach().cpu().numpy()
    else:
      f = lambda x: model(x, repr_layers=[layer])["representations"][layer][..., 1:(ln+1), :].detach().cpu().numpy()

    fx = f(x.to(device))[0]
    fx_h = np.zeros([ln, 1 if fast else 20, ln, fx.shape[-1]], dtype=np.float32)
    x = x.to(device) if fast else torch.tile(x, [20, 1]).to(device)
    with tqdm(total=ln, desc="Co-evolution prior") as pbar:
      for n in range(ln):  # for each position
        x_h = torch.clone(x)

        # mutate to all 20 aa
        x_h[:, n+1] = alphabet.mask_idx if fast else torch.arange(4, 24, device=device)
        fx_h[n] = f(x_h)
        pbar.update(1)

  # note: direction here differs from manuscript
  # positive = good
  # negative = bad
  return fx_h - fx


def jac_to_con(jac, alphabet_map, center=True, diag="remove", apc=True, symm=True):

  X = jac.copy()
  Lx,Ax,Ly,Ay = X.shape
  if Ax == 20:
    X = X[:,alphabet_map,:,:]

  if Ay == 20:
    X = X[:,:,:,alphabet_map]
    if symm and Ax == 20:
      X = (X + X.transpose(2,3,0,1))/2

  if center:
    for i in range(4):
      if X.shape[i] > 1:
        X -= X.mean(i,keepdims=True)

  contacts = np.sqrt(np.square(X).sum((1,3)))

  if symm and (Ax != 20 or Ay != 20):
    contacts = (contacts + contacts.T)/2

  if diag == "remove":
    np.fill_diagonal(contacts,0)

  if diag == "normalize":
    contacts_diag = np.diag(contacts)
    contacts = contacts / np.sqrt(contacts_diag[:,None] * contacts_diag[None,:])

  if apc:
    ap = contacts.sum(0,keepdims=True) * contacts.sum(1, keepdims=True) / contacts.sum()
    contacts = contacts - ap

  if diag == "remove":
    np.fill_diagonal(contacts,0)

  return {"jac":X, "contacts":contacts}
