#!/usr/bin/env python3
"""
Script untuk mengecek apakah DeepFace, TensorFlow, dan OpenCV berjalan di CPU atau GPU
"""

import sys
import platform

print("=" * 70)
print("CHECKING GPU/CPU USAGE")
print("=" * 70)

# 1. Check TensorFlow
print("\n[1] TensorFlow / Keras Configuration")
print("-" * 70)
try:
    import tensorflow as tf
    print(f"TensorFlow Version: {tf.__version__}")
    
    # Check GPUs
    gpus = tf.config.list_physical_devices('GPU')
    print(f"Number of GPUs detected: {len(gpus)}")
    
    if len(gpus) > 0:
        print("✅ GPU DETECTED:")
        for gpu in gpus:
            print(f"   - {gpu}")
        print("\n⚠️  Status: TensorFlow is set to use GPU")
        
        # Check if GPU is actually being used
        try:
            tf.config.experimental.reset_memory_stats('GPU:0')
            print("✅ GPU memory available and can be used")
        except:
            print("⚠️  GPU detected but may not be properly configured")
    else:
        print("❌ No GPU detected - Running on CPU only")
    
    # Check CPUs
    cpus = tf.config.list_physical_devices('CPU')
    print(f"\nCPUs available: {len(cpus)}")
    for cpu in cpus:
        print(f"   - {cpu}")
    
except Exception as e:
    print(f"❌ Error checking TensorFlow: {e}")

# 2. Check CUDA availability
print("\n[2] CUDA Configuration (for NVIDIA GPU)")
print("-" * 70)
try:
    import tensorflow as tf
    cuda_available = tf.sysconfig.get_build_info()['cuda_version']
    print(f"✅ CUDA Version: {cuda_available}")
    
    cudnn_version = tf.sysconfig.get_build_info()['cudnn_version']
    print(f"✅ cuDNN Version: {cudnn_version}")
except:
    print("❌ CUDA not available or TensorFlow not built with GPU support")

# 3. Check OpenCV
print("\n[3] OpenCV Configuration")
print("-" * 70)
try:
    import cv2
    print(f"OpenCV Version: {cv2.__version__}")
    
    # Check if OpenCV was built with CUDA
    cuda_support = cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, 'cuda') else 0
    if cuda_support > 0:
        print(f"✅ OpenCV CUDA support: YES ({cuda_support} devices)")
    else:
        print("❌ OpenCV CUDA support: NO (running on CPU)")
        
except Exception as e:
    print(f"❌ Error checking OpenCV: {e}")

# 4. Check DeepFace
print("\n[4] DeepFace Configuration")
print("-" * 70)
try:
    from deepface import DeepFace
    print("✅ DeepFace imported successfully")
    print("Note: DeepFace uses TensorFlow backend, so GPU usage depends on TensorFlow config")
    
except Exception as e:
    print(f"❌ Error importing DeepFace: {e}")

# 5. System Information
print("\n[5] System Information")
print("-" * 70)
print(f"OS: {platform.system()} {platform.release()}")
print(f"Python: {sys.version}")
print(f"Platform: {platform.machine()}")

# 6. Summary
print("\n" + "=" * 70)
print("SUMMARY & RECOMMENDATIONS")
print("=" * 70)

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    
    if len(gpus) > 0:
        print("\n✅ GPU is available - Program will run faster")
        print("\nCurrent configuration:")
        print("  - TensorFlow will try to use GPU automatically")
        print("  - DeepFace emotion analysis will run on GPU")
        print("  - OpenCV operations may run on CPU (unless CUDA-enabled)")
    else:
        print("\n❌ GPU not available - Program will run on CPU")
        print("\nPerformance impact:")
        print("  - Emotion analysis ~300-500ms per frame")
        print("  - Age/Gender/Race detection ~300-500ms per frame")
        print("  - Overall ~2-3 FPS expected")
        print("\nTo enable GPU support:")
        print("  1. Install NVIDIA GPU drivers")
        print("  2. Install CUDA Toolkit")
        print("  3. Install cuDNN")
        print("  4. Reinstall TensorFlow: pip install --upgrade tensorflow[and-cuda]")
        
except Exception as e:
    print(f"\n⚠️  Error in summary: {e}")

print("\n" + "=" * 70)
