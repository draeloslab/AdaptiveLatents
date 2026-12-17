import numpy as np
from adaptive_latents import ArrayWithTime, proPLS, proSVD
from adaptive_latents.utils import principle_angles, column_space_distance, is_orthonormal
from scipy.stats import special_ortho_group
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

#%%
# lower is better
def prosvd_residual_objective(A, Q):
    assert is_orthonormal(Q)
    original = A
    reconstructed = (A @ Q) @ Q.T
    return np.linalg.norm(original - reconstructed)**2

def pls_residual_objective(A, B, U, V):
    assert is_orthonormal(U) and is_orthonormal(V)
    return np.linalg.norm((A @ U) - (B @ V))**2

#%%
# higher is better
def prosvd_variance_objective(A, Q):
    # technically this is the PCA objective, but it's more comparable to the PLS objective
    assert is_orthonormal(Q)
    return np.trace(Q.T @ A.T @ A @ Q)

def pls_variance_objective(A, B, U, V):
    assert is_orthonormal(U) and is_orthonormal(V)
    return np.trace(U.T @ A.T @ B @ V)

# %% generate synthetic data
A = rng.uniform(size=(100, 10)) * np.arange(10)
B = A[:,:5] + rng.uniform(size=(A.shape[0], 5)) * .1
k = 2

# %% train proSVD
pro = proSVD(k=k, log_level=2)
pro.offline_run_on(A)

prosvd_residual_objective(A, pro.Q)

# %% train proPLS
pls = proPLS(k=k-1, log_level=2)
pls.offline_run_on([A,B])

pls_residual_objective(A, B, pls.u, pls.vh.T)
pls_variance_objective(A, B, pls.u, pls.vh.T)

# %% generate offline fits

# to fairly compare online and offline, we need the algorithms to be fit on the same data
offline_svds = []
for i in range(k,len(A)):

    u, s, vh = np.linalg.svd(A[:i], full_matrices=False)
    offline_svd_Q = vh[:k].T

    offline_svds.append(ArrayWithTime(offline_svd_Q, t=i))

offline_plss = []
for i in range(k,len(A)):
    u, s, vh = np.linalg.svd(A[:i].T @ B[:i], full_matrices=False)
    offline_pls_U = u[:,:k]
    offline_pls_V = vh[:k].T

    offline_plss.append(ArrayWithTime(offline_pls_U, t=i))

# %% generate random subspaces to compare to
# We aren't doing a formal permuation test here, but we're comparing to a similar null distriubtion
# https://www.jwilber.me/permutationtest/

Q_nulls = []
for _ in range(1000): # feel free to use more, the histogram will be smoother
    Q_null = special_ortho_group.rvs(random_state=rng,dim=A.shape[1])[:, :k]
    Q_nulls.append(Q_null)

# %% distance to offline SVD
fig, ax = plt.subplots()
ax.axvline(column_space_distance(offline_svd_Q, offline_svd_Q, method="grassmann"), color='k', linestyle='-', label='self distance')

ax.hist([column_space_distance(Q_null, offline_svd_Q, method="grassmann") for Q_null in Q_nulls], bins=100, density=True, label='random subspaces')
ax.axvline(column_space_distance(pro.Q, offline_svd_Q, method="grassmann"), color='r', linestyle='-', label='proSVD')
ax.axvline(column_space_distance(pls.u, offline_svd_Q, method="grassmann"), color='r', linestyle='--', label='proPLS')
ax.set_title('Grassmannian distance to offline SVD column space')
ax.set_xlabel('distance metric')
ax.set_ylabel('density')
ax.legend()

# %% distance to final offline SVD over time
fig, axs = plt.subplots(ncols=2, figsize=(10,5))

for ax, column_space_method in zip(axs, ['grassmann', 'frobenius']):
    for name, Q_series in [('proSVD', pro.log['Q']), ('offline SVD', offline_svds)]:
        distances = [column_space_distance(Q_t, offline_svd_Q, method=column_space_method) for Q_t in Q_series]
        t = [Q_t.t for Q_t in Q_series]
        ax.plot(t, distances, label=name)

    ax.axhline(column_space_distance(offline_svd_Q, offline_svd_Q), color='k', linestyle='-')

    ax.set_title(f'Distance to final offline SVD ({column_space_method})')
    ax.set_xlabel('sample in dataset')
    ax.set_ylabel('distance')
ax.legend()

# %% distance to offline PLS
fig, ax = plt.subplots()
ax.axvline(column_space_distance(offline_pls_U, offline_pls_U, method="grassmann"), color='k', linestyle='-', label='self distance')

ax.hist([column_space_distance(Q_null, offline_pls_U, method="grassmann") for Q_null in Q_nulls], bins=100, density=True, label='random subspaces')
ax.axvline(column_space_distance(pro.Q, offline_pls_U, method="grassmann"), color='r', linestyle='-', label='proSVD')
ax.axvline(column_space_distance(pls.u, offline_pls_U, method="grassmann"), color='r', linestyle='--', label='proPLS')
ax.set_title('Grassmannian distance to offline PLS column space')
ax.set_xlabel('distance metric')
ax.set_ylabel('density')
ax.legend()

# %% distance to final offline PLS over time
fig, axs = plt.subplots(ncols=2, figsize=(10,5))

for ax, column_space_method in zip(axs, ['grassmann', 'frobenius']):
    for name, Q_series in [('proPLS', pls.log['u']), ('offline PLS', offline_plss)]:
        distances = [column_space_distance(Q_t, offline_pls_U, method=column_space_method) for Q_t in Q_series]
        t = [Q_t.t for Q_t in Q_series]
        ax.plot(t, distances, label=name)

    ax.axhline(column_space_distance(offline_pls_U, offline_pls_U), color='k', linestyle='-')

    ax.set_title(f'Distance to final offline PLS ({column_space_method})')
    ax.set_xlabel('sample in dataset')
    ax.set_ylabel('distance')
ax.legend()

# %% stability over time for proSVD and proPLS
fig, axs = plt.subplots(ncols=2, figsize=(10,5))
pls.plot_space_stability(axs[0])
pro.plot_Q_stability(axs[1])

# %% Frobenius and Grassmann distance between adjacent u and Q matrices in time for proPLS and proSVD
proQs = pro.log['Q']
plsus = pls.log['u']
distQs = np.zeros(len(proQs)-1)
distus = np.full(len(plsus)-1,np.nan)
grassDistQs = np.zeros(len(proQs)-1)
grassDistus = np.zeros(len(plsus)-1)
for i in range(1,len(proQs)):
    distQs[i-1] = column_space_distance(proQs[i-1],proQs[i],method="frobenius")
    grassDistQs[i-1] = column_space_distance(proQs[i-1],proQs[i])
for i in range(1,len(plsus)):
    distus[i-1] = column_space_distance(plsus[i-1],plsus[i],method="frobenius")
    grassDistus[i-1] = column_space_distance(plsus[i-1],plsus[i], override_ortho_check=True) # Apparently not orthonormal

# %% Frobenius and Grassmann distance for offline SVD and PLS
distOfflineSVDs = np.zeros(len(offline_svds)-1)
distOfflineUs = np.zeros(len(offline_svds)-1)
grassDistOfflineSVDs = np.zeros(len(offline_svds)-1)
grassDistOfflineUs = np.zeros(len(offline_svds)-1)
for i in range(1,len(offline_svds)):
    distOfflineSVDs[i-1] = column_space_distance(offline_svds[i-1],offline_svds[i],method="frobenius")
    grassDistOfflineSVDs[i-1] = column_space_distance(offline_svds[i-1],offline_svds[i])
for i in range(1,len(offline_pls_U)):
    distOfflineUs[i-1] = column_space_distance(offline_plss[i-1],offline_plss[i],method="frobenius")
    grassDistOfflineUs[i-1] = column_space_distance(offline_plss[i-1],offline_plss[i])

print(distQs)
fig, axs = plt.subplots(ncols=2, figsize=(10,5))
axs[0].scatter(distQs, grassDistQs)
axs[0].set_title("Scatter of distance between adjacent Qs for proSVD")
axs[0].set_xlabel("Frobenius Distance")
axs[0].set_ylabel("Grassmann Distance")
axs[1].scatter(distOfflineSVDs, grassDistOfflineSVDs)
axs[1].set_title("Scatter of distance between adjacent Qs for offline SVD")
axs[1].set_xlabel("Frobenius Distance")
axs[1].set_ylabel("Grassmann Distance")

fig, axs = plt.subplots(ncols=2, figsize=(10,5))
axs[0].scatter(distus, grassDistus)
axs[0].set_title("Scatter of distance between adjacent Us for proPLS")
axs[0].set_xlabel("Frobenius Distance")
axs[0].set_ylabel("Grassmann Distance")
axs[1].scatter(distOfflineUs, grassDistOfflineUs)
axs[1].set_title("Scatter of distance between adjacent Us for offline PLS")
axs[1].set_xlabel("Frobenius Distance")
axs[1].set_ylabel("Grassmann Distance")

# %% principle angles between proSVD and proPLS spaces (in degrees)
angle = principle_angles(pls.u, pro.Q)
print("Angles:", angle * (360/(2*np.pi)))

# %% histogram of the objective value of all the spaces for proSVD's variance objective function
svdVarObj = prosvd_variance_objective(A,pro.Q) # TODO: Why histogram?

# %% something about proSVD's variance objective function over time
svdVarObjs = np.zeros(len(proQs))
svdResidObjs = np.zeros(len(proQs))
for i in range(0,len(proQs)):
    svdVarObjs[i] = prosvd_variance_objective(A,proQs[i])
    svdResidObjs[i] = prosvd_residual_objective(A,proQs[i])
fig, ax = plt.subplots()
ax.plot(range(0,len(proQs)),svdVarObjs)
ax.set_title("proSVD Variance Objective")
ax.set_xlabel("Time")
ax.set_ylabel("Variance Objective Value")

fig, ax = plt.subplots()
ax.plot(range(0,len(proQs)),svdResidObjs)
ax.set_title("proSVD Residual Objective")
ax.set_xlabel("Time")
ax.set_ylabel("Residual Objective Value")

# %% I'm interested in proSVD's two objective functions; please make a scatterplot of their values against each other
fig, ax = plt.subplots()
ax.scatter(svdVarObjs,svdResidObjs)
ax.set_title("proSVD Variance v. Residual Objective")
ax.set_xlabel("Variance Objective Value")
ax.set_ylabel("Residual Objective Value")

# %% histogram of the objective value of all the spaces for proPLS's variance objective function
# To evaluate some of the spaces, you'll need to choose a V; both  offline_pls_V and pls.vh.T are valid choices.
plsVarObjs = np.zeros(len(plsus))
plsResidObjs = np.zeros(len(plsus))
for i in range(0,len(plsus)):
    plsVarObjs[i] = pls_variance_objective(A,B,plsus[i],pls.vh.T)
    plsResidObjs[i] = pls_residual_objective(A,B,plsus[i],pls.vh.T)
fig, ax = plt.subplots()
ax.plot(range(0,len(plsus)),plsVarObjs)
ax.set_title("proPLS Variance Objective")
ax.set_xlabel("Time")
ax.set_ylabel("Variance Objective Value")

fig, ax = plt.subplots()
ax.plot(range(0,len(plsus)),plsResidObjs)
ax.set_title("proPLS Residual Objective")
ax.set_xlabel("Time")
ax.set_ylabel("Residual Objective Value")

fig,ax = plt.subplots()
ax.scatter(plsVarObjs, plsResidObjs)
ax.set_title("proPLS Variance v. Residual Objective")
ax.set_xlabel("Variance Objective Value")
ax.set_ylabel("Residual Objective Value")
plt.show()

# %% feel free to add any missing analyses here; once you've run this on the synthetic data, run it on the real data