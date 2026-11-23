from typing import Optional
import numpy as np
import librosa

def determine_hop(wav, win_length, T):
  
  hop = int((wav.shape[0]-win_length) // (T-1))
  frames = librosa.util.frame(wav, frame_length=win_length, hop_length=hop)
  assert frames.shape[1] >= T  
  return hop

def determine_hop_centered(wav_length, T):
  hop = int(wav_length/T+1)
  
  # librosa treats the multiple of hop as the next frame, the +1 is adjusting for that
  steps = int(np.ceil((wav_length+1)/hop)) 
  # shorter tokens may need to shorter the hop 
  if steps < T:
    hop -= 1 
  
  return hop

from typing import Literal

def make_vhops(wav, sr, win_length_ms=10, 
               T=50, n_mel=21,
               strategy: Literal['pad', 'truncate']='truncate'):  
  eps = np.finfo(float).eps    

  win = int(win_length_ms/1000*sr)

  if strategy=="pad":
    # Minimum length that can stably achieve T frames
    seqN = win + (T-1) * (T-1)
    if wav.shape[0] < seqN:
      # pad with zeros on the right
      wav = np.pad(wav, (0, seqN-wav.shape[0]), 'constant')

  hop = determine_hop(wav, win, T)
  melspec = librosa.feature.melspectrogram(y=wav, n_fft=win, 
                          win_length=win, hop_length=hop, 
                          n_mels=n_mel, sr=sr,
                          center=False,
                          fmax=sr//2)
  melspec = np.log10(melspec + eps)

  if strategy == "truncate":
    if melspec.shape[1] > T:
      melspec = melspec[:,:T]
      
  assert melspec.shape[1] == T
  
  values = melspec.ravel()
  return (values, hop)

def build_flatspec(wav, sr,
                   win_length_ms=10,
                   T=50, n_mel=21,
                   ):
  "An alias of make_vhops"
  return make_vhops(wav, sr, win_length_ms, T, n_mel, strategy="pad")

def build_flatspec_centered(wav, sr,
                   win_length_ms=10,
                   T=50, n_mel=21,
                   ):
  eps = np.finfo(float).eps    

  win = int(win_length_ms/1000*sr)

  hop = determine_hop_centered(wav.shape[0], T)
  melspec = librosa.feature.melspectrogram(y=wav, n_fft=win, 
                          win_length=win, hop_length=hop, 
                          n_mels=n_mel, sr=sr,
                          fmax=sr//2)
  melspec = np.log10(melspec + eps)
  
  assert melspec.shape[1] >= T
  if melspec.shape[1] > T:
    melspec = melspec[:,:T]
    # print(wavid_x, wav.shape, melspec.shape, hop)
  
  assert melspec.shape[1] == T
  
  values = melspec.ravel()
  return (values, hop)


def build_flatspec_gam(wav, sr,  
                   win_length_ms=10, 
                   hop_length_ms=5, 
                   te_k=9, 
                   fmax: Optional[int]=5000):
  import rpy2.robjects as robjects
  import rpy2.robjects.packages as rpackages
  ## <<-----------------------
  ## Start Setup R environment
  ## -----------------------
  
  mgcv = rpackages.importr("mgcv")
  robjects.r("""
    compute_gam_smooth = function(df_in, k=NA) {
      m <- gam(value~te(norm_t, freq, k=k), data=df_in)
      pred_frame <- expand.grid(norm_t=seq(0,1,length.out=50), freq=seq(1,21))
      pred_frame$fitted <- predict(m, pred_frame)
      return(pred_frame)
    }
  """)
  compute_gam_smooth = robjects.globalenv["compute_gam_smooth"]

  ## -----------------------
  ## End Setup R environment
  ## -----------------------/>>
  
  win_length = int(win_length_ms/1000*sr)
  hop_length = int(hop_length_ms/1000*sr)
  
  # get mel frequency axis
  melspec = librosa.feature.melspectrogram(
              y=wav, sr=sr, 
              n_fft=win_length, hop_length=hop_length, 
              n_mels=21, fmax=fmax)
  melspec = np.log10(melspec)

  values = melspec.ravel()
  ts = np.tile(np.arange(melspec.shape[1]), melspec.shape[0])
  norm_ts = ts / max(ts)
  fs = np.repeat(np.arange(melspec.shape[0]), melspec.shape[1])

  rdf = robjects.DataFrame({"norm_t": robjects.FloatVector(norm_ts), 
                        "freq": robjects.FloatVector(fs),
                        "value": robjects.FloatVector(values)})
  robjects.globalenv["rdf"] = rdf
  pred_frame = compute_gam_smooth(rdf, te_k)  # gam function - we dont need it
  smooth_vec = np.array(pred_frame.rx2("fitted")).astype(np.float32)
  # ts = np.array(pred_frame.rx2("norm_t"))
  # fs = np.array(pred_frame.rx2("freq"))

  return smooth_vec