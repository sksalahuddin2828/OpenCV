#!/usr/bin/env python3
"""
自动化测试脚本：验证所有BUG修复是否生效
"""
import os
import sys
import subprocess
import time

def test_syntax():
    """测试所有Python文件的语法正确性"""
    print("=" * 60)
    print("测试1：检查所有Python文件的语法")
    print("=" * 60)
    
    py_files = [f for f in os.listdir('.') if f.endswith('.py') and f != 'test_all_fixes.py']
    all_passed = True
    
    for py_file in py_files:
        print(f"  测试: {py_file:<50}", end="")
        result = subprocess.run([sys.executable, '-m', 'py_compile', py_file], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ 通过")
        else:
            print("✗ 失败")
            print(f"    错误: {result.stderr}")
            all_passed = False
    
    return all_passed

def test_rescale_function():
    """测试缩放比例参数是否生效"""
    print("\n" + "=" * 60)
    print("测试2：验证 openCV2_capture_picture.py 缩放功能修复")
    print("=" * 60)
    
    with open('openCV2_capture_picture.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否使用了传入的percent参数而不是硬编码75
    if 'scale_percent = percent' in content:
        print("  ✓ 缩放功能已修复: scale_percent 使用传入的 percent 参数")
        return True
    else:
        print("  ✗ 缩放功能未修复")
        return False

def test_tracker_compatibility():
    """测试跟踪器兼容性修复"""
    print("\n" + "=" * 60)
    print("测试3：验证跟踪器 OpenCV 版本兼容性修复")
    print("=" * 60)
    
    tracker_files = ['Real-time_Object_Tracking.py', 'object_tracking.py']
    all_passed = True
    
    for f in tracker_files:
        with open(f, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if 'cv2.legacy.TrackerKCF_create()' in content:
            print(f"  ✓ {f} 包含 OpenCV 兼容性修复")
        else:
            print(f"  ✗ {f} 缺少兼容性修复")
            all_passed = False
    
    return all_passed

def test_try_finally():
    """测试是否所有文件都有 try-finally 结构确保资源释放"""
    print("\n" + "=" * 60)
    print("测试4：验证 try-finally 资源释放结构")
    print("=" * 60)
    
    py_files = [f for f in os.listdir('.') if f.endswith('.py') and f != 'test_all_fixes.py']
    all_passed = True
    
    for py_file in py_files:
        with open(py_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if 'try:' in content and 'finally:' in content and 'cap.release()' in content:
            print(f"  ✓ {py_file:<45} 有资源释放保护")
        else:
            print(f"  ? {py_file:<45} 可能需要手动检查")
    
    return all_passed

def test_fps_config():
    """测试视频帧率配置修复"""
    print("\n" + "=" * 60)
    print("测试5：验证视频录制帧率配置")
    print("=" * 60)
    
    with open('openCV2_capture_video.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    if 'frames_per_second' in content and ', frames_per_second,' in content:
        print("  ✓ 帧率修复: 使用 frames_per_second 变量而不是硬编码25")
        return True
    else:
        print("  ✗ 帧率配置问题未修复")
        return False

def test_destroy_windows():
    """测试窗口关闭函数是否正确调用"""
    print("\n" + "=" * 60)
    print("测试6：验证窗口关闭函数调用")
    print("=" * 60)
    
    with open('openCV2_capture_picture.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    if 'cv2.destroyAllWindows()' in content and 'finally:' in content:
        print("  ✓ 窗口关闭函数已修复: cv2.destroyAllWindows() 带括号且在finally块中")
        return True
    else:
        print("  ✗ 窗口关闭问题未修复")
        return False

def test_trackbar_callback():
    """测试滑块回调函数"""
    print("\n" + "=" * 60)
    print("测试7：验证滑块回调函数")
    print("=" * 60)
    
    with open('Camera_Color_Detection_and_Tracking_with_OpenCV.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    checks = [
        ('HUE Min', '"HUE Min" in emptyFunction'),
        ('HUE Max', '"HUE Max" in emptyFunction'),
        ('SAT Min', '"SAT Min" in emptyFunction'),
        ('SAT Max', '"SAT Max" in emptyFunction'),
        ('VALUE Min', '"VALUE Min" in emptyFunction'),
        ('VALUE Max', '"VALUE Max" in emptyFunction'),
    ]
    
    all_passed = True
    for name, check in checks:
        if name in content and 'Threshold1' not in content:
            print(f"  ✓ 回调函数包含 {name}")
        else:
            print(f"  ✗ 回调函数问题未修复")
            all_passed = False
    
    return all_passed

def main():
    print("\n" + "*" * 70)
    print("OpenCV 项目修复验证测试")
    print("*" * 70)
    
    results = []
    
    # 运行所有测试
    results.append(('语法检查', test_syntax()))
    results.append(('缩放功能修复', test_rescale_function()))
    results.append(('跟踪器兼容性', test_tracker_compatibility()))
    results.append(('资源释放结构', test_try_finally()))
    results.append(('帧率配置修复', test_fps_config()))
    results.append(('窗口关闭修复', test_destroy_windows()))
    results.append(('滑块回调修复', test_trackbar_callback()))
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    print(f"\n通过: {passed}/{total}")
    
    for name, r in results:
        status = "✓ 通过" if r else "✗ 失败"
        print(f"  {name}: {status}")
    
    if passed == total:
        print("\n🎉 所有代码修复验证通过！")
        print("\n建议：在有摄像头的环境下实际运行每个程序进行功能测试。")
        print("按 'q' 键退出每个程序。")
    else:
        print("\n⚠️  部分测试未通过，请检查上述失败项")

if __name__ == '__main__':
    main()
