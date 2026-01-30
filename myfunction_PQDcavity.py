from scipy.linalg import block_diag
import numpy as np
from qutip import *

# -------------------------------------------------------
# Functions needed for vectorization of master equations
# -------------------------------------------------------
def vec_AX_to_vecX(A,dim):
    # Vectorization of the product matrix product A X: vec(AX)  = [I_dim(X) otimes A] vec(X) 
    # returns transformation of matrix A, which then acts on vectorized (column-wise) matrix X  
    # ------------
    # input
    # A : n x n square matrix as 2 dimensioal array
    # dim : integer, dimension n of A
    # ------------
    # return
    # np.array of dimension dim^2 x dim^2 - Matrix representation of A in superoperator space
   
    Id = np.identity(dim)
    return np.kron( Id,A)  
 

def vec_XA_to_vecX(A,dim):
    # Vectorization vec(X A) =( A^T otimes I_dim(X)) vec(X) 
    # returns transformation of matrix A, which then acts on vectorized (column-wise) matrix X  
    # ------------
    # input
    # A : n x n square matrix as 2 dimensioal array
    # dim : integer, dimension n of A
    # ------------
    # return
    # np.array of dimension dim^2 x dim^2 - Matrix representation of A in superoperator space
    
    Id = np.identity(dim)
    return np.kron( np.transpose(A), Id)

def vec_AXB_to_vecX(A,B):
    # Vectorization vec(A X B) =( B^T otimes A) vec(X) 
    # returns transformation of matrix A and B, which then acts on vectorized (column-wise) matrix X  
    # ------------
    # input
    # A : n x n square matrix as 2 dimensioal array
    # B : n x n square matrix as 2 dimensioal array
    # dim : integer, dimension n of A/B
    # ------------
    # return
    # np.array of dimension dim^2 x dim^2 - Matrix representation of the combined A and B in superoperator space
    
    return np.kron(np.transpose(B), A)
# -------------------------------------------------------
# -------------------------------------------------------

# -------------------------------------------------------
# Fermi function
# -------------------------------------------------------
def fermi(e,m,temp):
    # ------------
    # input:
    # e, float : energy
    # m, float : chemical potential
    # temp, float : temperature
    # ------------
    # return
    # float, value of Fermi-Dirac distribution for given input
    
    return 1 / (1 + np.exp((e-m)/temp))
# -------------------------------------------------------
# -------------------------------------------------------


# -------------------------------------------------------
# Construction of Linbladian
# -------------------------------------------------------
def build_Lindbladian(args):
    
    # build Lindbladian (Nathan-Rudner version 'Universial Lindblad equation', (slightly) beyond secular approximation
    # need to know: function depends on qutip to define relevant operators 
    # ---------------
    # input
    # args : dictionary of all physical parameters
    # args contains :
        # ---------------
        # QD parameters:
        # t1L, float : tunnel amplitude between QD 1 and left (L) lead
        # t1R, float : tunnel amplitude between QD 1 and right (R) lead
        # t2L, float : tunnel amplitude between QD 2 and left (L) lead
        # t2R, float : tunnel amplitude between QD 2 and right (R) lead
        # epsilon1, float : energy of QD1
        # epsillon2, float: energy of QD2
        # Coulomb, float: on-site Coulomb interaction constant 
        # Vb, float: applied bias voltage (symmetric bias assumed)
        # T, float: temperature of leads (same for L and R)
        # ---------------
        # cavity parameters:
        # omega_c, float: frequency of cavity coupled to QD 1
        # omega_a, float: frequency of ancillary cavity (mimicking transmission line)
        # gamma_c, float: loss rate of cavity coupled to QD 1
        # gamma_a, float:  loss rate of ancillary cavity (mimicking transmission line)
        # ---------------
        # further parameters:
        # lambda, float: dispersive coupling strength between central cavity and QD 1
    # ---------------
    # ---------------
    # output: 
    # full Lindbladian in superoperator space with shape (144,144) (zero and single photon sector for 4 QD states)
    # ---------------
    # vectorized representation of stationary state density matrix, np.array with shape (144,) based on spectral decomposition, 
        # WARNING: !!! spectral decompostion not necessarily stable for large enough matrices !!!
    # ---------------
    # observables: dictionary containing the vectorised operators to determine corresponding observable 
        # observables contains:
        # ---------------
        # op_na, np.array with shape (144,) : operator n_a (number operator for photons in ancillary cavity)
        # op_nc, np.array with shape (144,) : operator n_c (number operator for photons in central cavity)
        # op_nQD1, np.array with shape (144,) : operator n_QD1 (number operator for electrons on QD 1)
        # op_nQD2, np.array with shape (144,) : operator n_QD2 (number operator for electrons on QD 2)
        # op_nQD12, np.array with shape (144,) : operator n_QD1 n_QD2  (number operator for electrons on QD 1 AND QD 2, double occupancy)
        # op_IL, np.array with shape (144,) : operator I_L (current operator for electrons leaving L lead
        # op_IR, np.array with shape (144,) : operator I_R (current operator for electrons leaving R lead
    # ---------------
    # ---------------
 
    
    # unravel all relevant parameters stored in dictionary args
    # tunnel couplings between QDs and leads 
    t1L = args['t1L']
    t2L = args['t2L']
    t1R = args['t1R']
    t2R = args['t2R']

    # other QD definitions 
    eps1 = args['epsilon1']
    eps2 = args['epsilon2']
    U = args['Coulomb']
    vb = args['Vb']
    muL = vb/2  #symmetric bias, muL = -muR
    muR = -vb/2 #symmetric bias
    temp = args['T']
    TL = temp
    TR = temp

    # cavity properties
    freqc = args['omega_c']
    freqa = args['omega_a']
    ratec = args['gamma_c']
    ratea = args['gamma_a']

    # cavity - PQD coupling
    lambda_int = args['lambda']
    
   
    # define creation/anniliation operator using qutip!
    N_B, N_A, N_el = 2,2,2

    fid = qeye([2] * N_el)

    d1full = tensor(tensor(identity(N_B), identity(N_A)),fdestroy(2,0))
    d2full = tensor(tensor(identity(N_B), identity(N_A)), fdestroy(2,1))
    bfull = tensor(tensor( destroy(N_B), identity(N_A)),fid)
    afull = tensor( tensor(identity(N_B), destroy(N_A)),fid)
    
    dim =12 # number of states 4 + 4 + 4: 4 electronic states for 0 photons, 4 electronic states for 1 photon in ancillary cavity, 4 electronic states for 1 photon in central cavity,  
    dim2 = dim**2 #Hilbert space dimension
    
    # define system Hamiltonians
    #ancillary cavity
    H_A = freqa * afull.dag() * afull
    # central cavity
    H_C = freqc * bfull.dag() * bfull
    # parallel QD 
    H_PQD = eps1 * d1full.dag() * d1full + eps2 * d2full.dag() * d2full + U * d1full.dag() * d1full * d2full.dag() * d2full
    # additional contribution from quantum cascade approach
    H_cas = 1j * np.sqrt(ratea * ratec) *  afull.dag() * bfull - 1j * np.sqrt(ratea * ratec)* bfull.dag() * afull
    # dispersive cavity-PQD interactio
    H_dis = lambda_int * bfull.dag() * bfull * d1full.dag() * d1full

    # full system Hamiltonian
    Htotfull = H_A + H_C + H_PQD + H_cas + H_dis
    
    # convert qutip obj into np array (in single photon subspace)
    Htot = Htotfull.full()[:dim,:dim]
    
    #define number-operators
    
    nafull = afull.dag() * afull
    ncfull = bfull.dag() * bfull
    nQD12full = d1full.dag() * d1full * d2full.dag() * d2full
    nQD1full = d1full.dag() * d1full - nQD12full
    nQD2full = d2full.dag() * d2full - nQD12full
    
    na = nafull.full()[:dim,:dim]
    nc = ncfull.full()[:dim,:dim]
    nQD1 = nQD1full.full()[:dim,:dim]
    nQD2 = nQD2full.full()[:dim,:dim]
    nQD12 = nQD12full.full()[:dim,:dim]
    
    na_empty = np.identity(dim) - na
    nc_empty = np.identity(dim) - nc
    nQD1_empty = np.identity(dim) - nQD1
    nQD2_empty = np.identity(dim) - nQD2
    
    # define cavity projections in reduced space
    Pi0 = nc_empty
    Pi1 = nc
    
    # reduced annihiltion/creation operators
    d1 = d1full.full()[:dim,:dim]
    ddag1 = d1full.dag().full()[:dim,:dim]
    
    d2 = d2full.full()[:dim,:dim]
    ddag2 = d2full.dag().full()[:dim,:dim]
    
    # list of eigenenergies for the QD Hamiltonian
    spec_H = np.array([0,eps2, eps1, eps2 + eps1 + U, 0, eps2, eps1, eps2 + eps1 + U, 0,eps2, eps1 + lambda_int, eps2 + eps1 + U + lambda_int])
      
    
    # build jump operators
    #QD1 
    J1plus_left_dummy = np.sqrt(2 * np.pi) * t1L *  ddag1
    J1plus_left = np.zeros((dim,dim)) + 0j
    
    J1plus_right_dummy = np.sqrt(2 * np.pi) * t1R * ddag1 
    J1plus_right = np.zeros((dim,dim)) + 0j
    
    J1minus_left_dummy = np.sqrt(2 * np.pi) * t1L * d1 
    J1minus_left = np.zeros((dim,dim)) + 0j
    
    J1minus_right_dummy = np.sqrt(2 * np.pi) * t1R * d1 
    J1minus_right = np.zeros((dim,dim)) + 0j
    
    # QD 2
    J2plus_left_dummy = np.sqrt(2 * np.pi) * t2L * ddag2
    J2plus_left = np.zeros((dim,dim)) + 0j
    
    J2plus_right_dummy = np.sqrt(2 * np.pi) * t2R * ddag2
    J2plus_right = np.zeros((dim,dim)) + 0j
    
    J2minus_left_dummy = np.sqrt(2 * np.pi) * t2L * d2
    J2minus_left = np.zeros((dim,dim)) + 0j
    
    J2minus_right_dummy =  np.sqrt(2 * np.pi) * t2R * d2
    J2minus_right = np.zeros((dim,dim)) + 0j
    
    # add correct energy prefactor (beyond rotating wave approximation)
    for m in range(dim):
        for n in range(dim):
            EpL = fermi(spec_H[m] - spec_H[n], muL, TL)
            EhL = 1 - fermi(spec_H[n] - spec_H[m], muL, TL)
            EpR = fermi(spec_H[m] - spec_H[n], muR, TR)
            EhR = 1 - fermi(spec_H[n] - spec_H[m] , muR, TR)
    
            # QD 1 coupled to cavity
            J1plus_left[m,n] = J1plus_left_dummy[m,n] * np.sqrt(EpL)
            J1plus_right[m,n] = J1plus_right_dummy[m,n] * np.sqrt(EpR)
            J1minus_left[m,n] = J1minus_left_dummy[m,n] * np.sqrt(EhL)
            J1minus_right[m,n] = J1minus_right_dummy[m,n] * np.sqrt(EhR)
    
            #QD 2
            J2plus_left[m,n] = J2plus_left_dummy[m,n] * np.sqrt(EpL)
            J2plus_right[m,n] = J2plus_right_dummy[m,n] * np.sqrt(EpR)
            J2minus_left[m,n] = J2minus_left_dummy[m,n] * np.sqrt(EhL)
            J2minus_right[m,n] = J2minus_right_dummy[m,n] * np.sqrt(EhR)
        
    
    
    
    # add jump operators: combine incoming/outgoing ones for left/right lead 
    
    Jtotplus_left = J1plus_left  + J2plus_left
    Jtotplus_right =  J1plus_right  + J2plus_right 
    
    Jtotminus_left =  J1minus_left   + J2minus_left 
    Jtotminus_right =  J1minus_right  + J2minus_right 

    # get Lambshift 
    #Htot += build_Lambshift_cavity(args) 
    
    # build superoperator
    # Commutator term (unitary evolution)
    L1 = -1j *  (vec_AX_to_vecX(Htot,dim)  - vec_XA_to_vecX(Htot,dim))

    # dissipation terms
    # anti commutator term + L
    LLp =  - 0.5  * ( vec_AX_to_vecX( np.conjugate(Jtotplus_left.transpose()) @ Jtotplus_left ,dim) 
                     +  vec_XA_to_vecX( np.conjugate(Jtotplus_left.transpose()) @ Jtotplus_left, dim))
    
    
    # anti commutator term + R
    LRp =  - 0.5  * ( vec_AX_to_vecX(np.conjugate(Jtotplus_right.transpose()) @ Jtotplus_right ,dim) 
                     +  vec_XA_to_vecX(np.conjugate(Jtotplus_right.transpose()) @ Jtotplus_right, dim))
    
    # anti commutator term - L
    LLm =  - 0.5  * ( vec_AX_to_vecX( np.conjugate(Jtotminus_left.transpose()) @ Jtotminus_left ,dim) 
                     +  vec_XA_to_vecX(np.conjugate(Jtotminus_left.transpose()) @ Jtotminus_left, dim))
    
    # anti commutator term - R
    LRm =  - 0.5  * (vec_AX_to_vecX( np.conjugate(Jtotminus_right.transpose()) @ Jtotminus_right ,dim) 
                     +  vec_XA_to_vecX(np.conjugate(Jtotminus_right.transpose()) @ Jtotminus_right, dim))
    
    # jump terms  + L
    LLp_jump = vec_AXB_to_vecX( Jtotplus_left, np.conjugate(Jtotplus_left.transpose()))
    
    # jump terms + R 
    LRp_jump = vec_AXB_to_vecX( Jtotplus_right, np.conjugate(Jtotplus_right.transpose()))
    
    # jump terms - L 
    LLm_jump = vec_AXB_to_vecX( Jtotminus_left , np.conjugate(Jtotminus_left.transpose()))
    
    # jump terms - R 
    LRm_jump = vec_AXB_to_vecX( Jtotminus_right , np.conjugate( Jtotminus_right.transpose()) )

    # collect terms adding (plus) and remmoving (minus) an electron
    Lel_L_minus = LLm + LLm_jump
    Lel_L_plus = LLp + LLp_jump

    Lel_R_minus = LRm + LRm_jump
    Lel_R_plus = LRp + LRp_jump
    
    # collect all terms for L and R lead
    Lel_left  = Lel_L_minus + Lel_L_plus
    Lel_right = Lel_R_minus + Lel_R_plus
    # full electronic dissipation
    Lel = Lel_left + Lel_right
    
    # add photon dissipation
    Jphfull = np.sqrt(2 * ratea) * afull +  np.sqrt(2 * ratec) * bfull
    Jphfulldag = Jphfull.dag() 
    Jph = Jphfull.full()[:dim,:dim]
    Jphdag = Jphfulldag.full()[:dim,:dim]
    
    #Lindblad terms
    Lph1 = - 0.5 * (vec_AX_to_vecX(Jphdag @ Jph ,dim) +  vec_XA_to_vecX(Jphdag @ Jph, dim))
    Lph2 = vec_AXB_to_vecX(Jph, Jphdag)
    
    Lph = Lph1 + Lph2
    
    #define full Liouvillian
    Lfull =  L1 + Lel + Lph

    # define current operators for L/R lead using jump operators
    IL = - np.conjugate(np.transpose(Jtotminus_left)) @ Jtotminus_left + np.conjugate(np.transpose(Jtotplus_left)) @ Jtotplus_left
    IR = - np.conjugate(np.transpose(Jtotminus_right)) @ Jtotminus_right + np.conjugate(np.transpose(Jtotplus_right)) @ Jtotplus_right

    # dictionary contain all vectorized operators for observables
    observables = {'op_na' : na.T.flatten() , # photon number in ancillary cavity 
                   'op_nc' : nc.T.flatten() , # photon number in central cavity 
                   'op_nQD1' : nQD1.T.flatten() , # electron number on QD 1
                   'op_nQD2' : nQD2.T.flatten() , # electron number on QD 2
                   'op_nQD12' : nQD12.T.flatten() , # electron number on QD 1 AND QD 2 (double occupancy)
                   'op_IL' : IL.T.flatten() , # current operator L lead
                   'op_IR' : IR.T.flatten() } # current operator R lead

    # calculate stationary state density matrix via spectral decompostion
    # find eigenvalues, left and right eigenvectors
    ew, evl, evr = eig(Lfull, left = True) 
    
    idx = np.real(ew).argsort()[::-1]   
    ew = ew[idx]
    evl = evl[:,idx]
    evr = evr[:,idx] 

    # define inital state (some needed to calculate stationry state)
    initial = np.zeros(144) + 0j
    initial[0] = 1

    # stationary state
    rho_ss = 1/np.dot(np.conjugate(evl[:,0]),evr[:,0]) * np.dot(np.conjugate(evl[:,0]), initial) * evr[:,0]

    return Lfull, rho_ss, observables
# -------------------------------------------------------
# -------------------------------------------------------
    
    

# -------------------------------------------------------
# Initial state of vectorized density matrix
# -------------------------------------------------------
def get_initial_vecDM(p1,p2,pd, dimension = 12):
    # construct inital density matrix for a linear combination of given occupation probabilites of the QDs for electronic degrees of freedom
    # state of photons is chosen as: occupied ancillary cavity, empty central cavity coupled to PQD system
    # ---------------
    # input
    # p1, float : probability of only QD 1 occupied
    # p2, float : probability of only QD 2 occupied
    # pd, float : probability of both, QD 1 and QD 2, occupied
    # dimension, int : sets dimension of Hilbert space, dimension = 12 corresponds to PQD + cavity within the single photon subspace
    # ---------------
    # ---------------
    # output: 
    # vectorized density matrix of initial state with (144,)
    # ---------------


    # electronic part
    # determine probability of empty PQD state
    p0 = 1 - p1 - p2 - pd
    # fermionic empty/occupied for each mode
    vac = basis(2, 0)  # |0>
    occ = basis(2, 1)  # |1>
    # full fermionic states of 2 modes
    state_00 = tensor(vac, vac)  # (1,0,0,0)
    state_10 = tensor(occ, vac)  # (0,0,1,0)
    state_01 = tensor(vac, occ) # (0,1,0,0)
    state_11 = tensor(occ, occ)
    # inital density for electronic degrees of freedom -> linear combination of given probabilities
    rho_fermions = (p0 * ket2dm(state_00)+ p1 * ket2dm(state_10) + p2 * ket2dm(state_01) + pd * ket2dm(state_11))

    # photonic part
    N_B, N_A = 2,2
    phi_B = basis(N_B,0 ) # empty central cavity
    phi_A = basis(N_A,1)  # full anicillary cavity
    # inital density for photonic degrees of freedom
    rho_BA = ket2dm(tensor(phi_B, phi_A))

    # full density matrix
    rhofull_ini = tensor(rho_BA, rho_fermions)
    # density matrix restricted to single photon subspace
    rho_ini = rhofull_ini.full()[:dimension,:dimension]

    #vectorized density matrix (column-major)
    rho_ini_vec = rho_ini.T.flatten() + 0j

    return rho_ini_vec
# -------------------------------------------------------
# -------------------------------------------------------
        


# -------------------------------------------------------
# Time evolution of vectorized density matrix 
#   (Spectral decomposition of matrix)
# -------------------------------------------------------
from scipy.linalg import eig, eigvals

def spec_decomp(L, t, initial):
    
    # !!! Only works if the system has unique stationary state and dimension of L is not too big !!!
    
    # Input:
    #  -- L:  effective Liouvillian 
    #  -- t: time grid  for which transient is calculated
    #  -- initial: initial density matrix (vectorized) at time t_0 = 0
    # ________________
    # Output:
    # rho(t) according to spectral decomposition 
    # rho_ss : stationary state 

    # get eigenvalues (eval), left eigenvectors (ev_l) and right eigenvalues (ev_r) of Liouvillian L
    eval, ev_l, ev_r = eig(L, left = True, right = True)   


    # sort eigenvalues and -vectors        
    idx = np.real(eval).argsort()[::-1]   
    ew = eval[idx]
    evl = ev_l[:,idx]
    evr = ev_r[:,idx]
    
    dim = ew.shape[0]

    # empty array for time evolution
    spec_sum = np.zeros((dim,t.shape[-1])) + 0j

    # calculate stationary state (based on eigenvectors for eigenvalue = 0)
    rho_ss = 1/np.dot(np.conjugate(evl[:,0]),evr[:,0]) * np.dot(np.conjugate(evl[:,0]), initial) * evr[:,0] 

    # collect all decaying modes
    for i in range((dim-1)):
        # sum all contributions except for steady state eigenvalues = 0
        spec_sum += 1/np.dot(np.conjugate(evl[:,i+1]),evr[:,i+1]) * np.dot(np.conjugate(evl[:,i+1]), initial) * np.exp(ew[i+1] *  t[None,:]) * evr[:,i+1,None] 
        
    
    spec_sum = spec_sum + rho_ss[:,None]
  
    return spec_sum, rho_ss
    




