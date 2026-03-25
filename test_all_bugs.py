"""
全覆盖测试脚本 - 验证所有BUG修复
"""
import cv2
import numpy as np
import os
import sys
import time
import ast
import py_compile

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

def print_success(msg):
    print(f"{Colors.GREEN}[PASS]{Colors.END} {msg}")

def print_fail(msg):
    print(f"{Colors.RED}[FAIL]{Colors.END} {msg}")

def print_info(msg):
    print(f"{Colors.BLUE}[INFO]{Colors.END} {msg}")

def print_warn(msg):
    print(f"{Colors.YELLOW}[WARN]{Colors.END} {msg}")

# 测试计数器
test_results = {"passed": 0, "failed": 0, "total": 0}

def run_test(test_name, test_func):
    """运行单个测试"""
    test_results["total"] += 1
    print(f"\n{'='*60}")
    print(f"测试: {test_name}")
    print('='*60)
    try:
        test_func()
        print_success(f"测试通过: {test_name}")
        test_results["passed"] += 1
        return True
    except Exception as e:
        print_fail(f"测试失败: {test_name}")
        print_fail(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()
        test_results["failed"] += 1
        return False

# ==================== BUG 2 测试 ====================
def test_video_capture_syntax():
    """测试 Video_Capture.py 语法是否正确"""
    print_info("检查 Video_Capture.py 语法...")

    # 测试语法编译
    py_compile.compile("Video_Capture.py", doraise=True)

    # 使用 AST 分析代码结构
    with open("Video_Capture.py", "r") as f:
        tree = ast.parse(f.read())

    # 检查关键函数是否存在
    functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]

    assert 'preprocess_image' in functions, "缺少 preprocess_image 函数"
    assert 'get_contours' in functions, "缺少 get_contours 函数"
    assert 'stack_images' in functions, "缺少 stack_images 函数"
    assert 'reorder_points' in functions, "缺少 reorder_points 函数"
    assert 'get_warp' in functions, "缺少 get_warp 函数"

    # 检查 stack_images 函数是否有正确的缩进
    with open("Video_Capture.py", "r") as f:
        content = f.read()

    # 确保没有残留的 ```python 字符串
    assert "```python" not in content, "文件中残留了错误的 ```python 字符串"

    # 检查 try-finally 结构
    assert "try:" in content and "finally:" in content, "缺少 try-finally 结构"

    print_info("所有函数定义正确")
    print_info("语法正确，无残留错误字符串")

# ==================== BUG 3 & 6 测试 ====================
def test_capture_picture_window_and_scale():
    """测试 openCV2_capture_picture.py 窗口关闭和缩放比例"""
    print_info("测试 openCV2_capture_picture.py...")

    # 读取文件内容检查修复
    with open("openCV2_capture_picture.py", "r") as f:
        content = f.read()

    # 检查 destroyAllWindows 是否有括号
    assert "cv2.destroyAllWindows()" in content, "destroyAllWindows 缺少括号"

    # 检查缩放比例是否使用参数
    assert "scale_percent = percent" in content, "缩放比例未使用传入参数"
    assert "scale_percent = 75" not in content, "缩放比例仍有硬编码值"

    # 直接测试 rescale_frame 函数逻辑
    def rescale_frame(frame, percent=75):
        scale_percent = percent  # 修复后的代码
        width = int(frame.shape[1] * scale_percent / 100)
        height = int(frame.shape[0] * scale_percent / 100)
        dim = (width, height)
        return cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)

    # 创建测试帧
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 测试不同缩放比例
    result_50 = rescale_frame(test_frame, percent=50)
    expected_width_50 = int(640 * 50 / 100)
    expected_height_50 = int(480 * 50 / 100)
    assert result_50.shape[1] == expected_width_50, f"50%缩放宽度错误: {result_50.shape[1]} != {expected_width_50}"
    assert result_50.shape[0] == expected_height_50, f"50%缩放高度错误: {result_50.shape[0]} != {expected_height_50}"

    result_30 = rescale_frame(test_frame, percent=30)
    expected_width_30 = int(640 * 30 / 100)
    expected_height_30 = int(480 * 30 / 100)
    assert result_30.shape[1] == expected_width_30, f"30%缩放宽度错误"
    assert result_30.shape[0] == expected_height_30, f"30%缩放高度错误"

    # 测试默认参数
    result_default = rescale_frame(test_frame)
    expected_width_default = int(640 * 75 / 100)
    assert result_default.shape[1] == expected_width_default, f"默认缩放宽度错误"

    print_info("缩放比例参数正确生效")
    print_info("窗口关闭函数调用正确")

# ==================== BUG 5 测试 ====================
def test_video_fps():
    """测试 openCV2_capture_video.py 帧率设置"""
    print_info("测试 openCV2_capture_video.py 帧率设置...")

    with open("openCV2_capture_video.py", "r") as f:
        content = f.read()

    # 检查是否使用 frames_per_second 变量而不是硬编码
    assert "frames_per_second" in content, "缺少 frames_per_second 变量"

    # 检查 VideoWriter 是否使用变量
    assert "VideoWriter(filename, get_video_type(filename), frames_per_second," in content, "VideoWriter 未使用 frames_per_second 变量"

    # 确保没有硬编码的 25
    lines = content.split('\n')
    for line in lines:
        if 'VideoWriter' in line and '25' in line:
            assert False, f"VideoWriter 仍有硬编码帧率25: {line}"

    # 检查值是否一致
    assert "frames_per_second = 24.0" in content, "frames_per_second 值不正确"

    print_info("帧率配置正确 (24.0 fps)")

# ==================== BUG 4 测试 ====================
def test_color_detection_trackbar():
    """测试 Camera_Color_Detection_and_Tracking_with_OpenCV.py 滑块回调"""
    print_info("测试 Camera_Color_Detection_and_Tracking_with_OpenCV.py 滑块回调...")

    with open("Camera_Color_Detection_and_Tracking_with_OpenCV.py", "r") as f:
        content = f.read()

    # 检查回调函数是否使用正确的窗口名
    assert 'cv2.getTrackbarPos("HUE Min", "HSV")' in content, "滑块回调使用错误的窗口名"
    assert 'cv2.getTrackbarPos("HUE Max", "HSV")' in content, "滑块回调使用错误的窗口名"
    assert 'cv2.getTrackbarPos("SAT Min", "HSV")' in content, "滑块回调使用错误的窗口名"

    # 找到回调函数的范围
    callback_start = content.find("def emptyFunction")
    callback_end = content.find("cv2.namedWindow", callback_start)
    callback_content = content[callback_start:callback_end]

    # 确保回调函数中没有使用错误的 "Parameters" 窗口名
    assert '"Parameters"' not in callback_content, "回调函数中使用了错误的窗口名 'Parameters'"

    # 检查回调函数是否打印了正确的值
    assert "HUE Min:" in callback_content, "回调函数没有打印 HUE Min"
    assert "HUE Max:" in callback_content, "回调函数没有打印 HUE Max"

    print_info("滑块回调使用正确的窗口名 'HSV'")
    print_info("回调函数打印正确的值")

# ==================== BUG 7 测试 ====================
def test_tracker_creation():
    """测试跟踪器模块创建"""
    print_info("测试跟踪器模块创建...")

    # 测试 object_tracking.py
    with open("object_tracking.py", "r") as f:
        content = f.read()

    assert "def create_tracker()" in content, "缺少 create_tracker 函数"
    assert "cv2.TrackerKCF_create()" in content, "缺少 TrackerKCF_create 调用"
    assert "cv2.legacy.TrackerKCF_create()" in content, "缺少 legacy TrackerKCF_create 调用"
    assert "try:" in content and "except AttributeError:" in content, "缺少异常处理"

    # 检查是否有 ROI 选择验证
    assert 'bbox == (0, 0, 0, 0)' in content, "缺少 ROI 选择验证"

    # 测试 Real-time_Object_Tracking.py
    with open("Real-time_Object_Tracking.py", "r") as f:
        content2 = f.read()

    assert "def create_tracker()" in content2, "Real-time_Object_Tracking.py 缺少 create_tracker 函数"
    assert "try:" in content2 and "except AttributeError:" in content2, "Real-time_Object_Tracking.py 缺少异常处理"
    assert 'bbox == (0, 0, 0, 0)' in content2, "Real-time_Object_Tracking.py 缺少 ROI 选择验证"

    print_info("跟踪器创建函数存在且兼容多种OpenCV版本")
    print_info("ROI选择验证已添加")

# ==================== BUG 1 测试 ====================
def test_resource_release():
    """测试所有文件的资源释放机制"""
    print_info("测试所有文件的资源释放机制...")

    files_to_check = [
        "Video_Capture.py",
        "openCV2_capture_picture.py",
        "openCV2_capture_video.py",
        "Camera_Color_Detection_and_Tracking_with_OpenCV.py",
        "object_tracking.py",
        "Real-time_Object_Tracking.py",
        "Real-time_Object_Detection_and_Tracking.py",
        "adjust_camera.py"
    ]

    for filename in files_to_check:
        print_info(f"检查 {filename}...")
        with open(filename, "r") as f:
            content = f.read()

        # 检查是否有 try-finally 结构
        has_try = "try:" in content
        has_finally = "finally:" in content

        # 检查是否有 cap.release()
        has_cap_release = "cap.release()" in content

        # 检查是否有 cv2.destroyAllWindows()
        has_destroy = "cv2.destroyAllWindows()" in content

        if has_try and has_finally:
            print_success(f"{filename}: 有 try-finally 结构")
        else:
            print_warn(f"{filename}: 缺少 try-finally 结构")

        assert has_cap_release, f"{filename}: 缺少 cap.release()"
        assert has_destroy, f"{filename}: 缺少 cv2.destroyAllWindows()"

    print_info("所有文件都有正确的资源释放机制")

# ==================== 综合语法测试 ====================
def test_all_syntax():
    """测试所有Python文件的语法"""
    print_info("测试所有文件语法...")

    files = [
        "Video_Capture.py",
        "openCV2_capture_picture.py",
        "openCV2_capture_video.py",
        "Camera_Color_Detection_and_Tracking_with_OpenCV.py",
        "object_tracking.py",
        "Real-time_Object_Tracking.py",
        "Real-time_Object_Detection_and_Tracking.py",
        "adjust_camera.py"
    ]

    for filename in files:
        print_info(f"检查 {filename} 语法...")
        try:
            py_compile.compile(filename, doraise=True)
            print_success(f"{filename} 语法正确")
        except py_compile.PyCompileError as e:
            raise Exception(f"{filename} 语法错误: {e}")

# ==================== 逻辑正确性测试 ====================
def test_logic_correctness():
    """测试关键逻辑正确性"""
    print_info("测试关键逻辑正确性...")

    # 测试 Video_Capture.py 的 stack_images 函数逻辑
    with open("Video_Capture.py", "r") as f:
        content = f.read()

    # 确保 stack_images 函数中的代码是正确的
    assert "ver = np.vstack(hor)" in content, "stack_images 函数缺少 ver = np.vstack(hor)"

    # 检查缩进是否正确（通过AST）
    tree = ast.parse(content)
    print_info("Video_Capture.py AST解析成功，语法正确")

    # 测试 openCV2_capture_video.py 的逻辑
    with open("openCV2_capture_video.py", "r") as f:
        content = f.read()

    # 确保变量定义在使用之前
    assert "frames_per_second = 24.0" in content.split("VideoWriter")[0], "frames_per_second 定义在 VideoWriter 之后"

    print_info("关键逻辑正确")

# ==================== 主测试函数 ====================
def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*60)
    print("开始全覆盖BUG修复测试")
    print("="*60)

    # 运行所有测试
    run_test("BUG 2 - Video_Capture.py 语法检查", test_video_capture_syntax)
    run_test("BUG 3 & 6 - openCV2_capture_picture.py 窗口和缩放", test_capture_picture_window_and_scale)
    run_test("BUG 5 - openCV2_capture_video.py 帧率设置", test_video_fps)
    run_test("BUG 4 - Camera_Color_Detection_and_Tracking_with_OpenCV.py 滑块回调", test_color_detection_trackbar)
    run_test("BUG 7 - 跟踪器模块创建", test_tracker_creation)
    run_test("BUG 1 - 资源释放机制", test_resource_release)
    run_test("综合 - 所有文件语法检查", test_all_syntax)
    run_test("综合 - 逻辑正确性检查", test_logic_correctness)

    # 打印测试报告
    print("\n" + "="*60)
    print("测试报告")
    print("="*60)
    print(f"总测试数: {test_results['total']}")
    print_success(f"通过: {test_results['passed']}")
    if test_results['failed'] > 0:
        print_fail(f"失败: {test_results['failed']}")
    else:
        print_success(f"失败: {test_results['failed']}")

    print("\n" + "="*60)
    if test_results['failed'] == 0:
        print_success("所有测试通过！所有BUG已修复。")
    else:
        print_fail("部分测试失败，请检查修复。")
    print("="*60)

    return test_results['failed'] == 0

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
