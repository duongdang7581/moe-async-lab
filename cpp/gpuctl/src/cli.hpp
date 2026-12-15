// Giao diện dòng lệnh của gpuctl.
//
//   gpuctl discover                      xem GPU, MIG, MPS của máy
//   gpuctl plan   -f gpu-stack.yml       xem kế hoạch, không thay đổi gì
//   gpuctl up     -f gpu-stack.yml       dựng: MIG -> MPS -> container
//   gpuctl status -f gpu-stack.yml       xem container và giới hạn đang áp
//   gpuctl down   -f gpu-stack.yml       dọn sạch, trả GPU về như cũ
//
// Thêm --simulate a100-80gb,rtx4090 (đặt trước tên lệnh) để chạy trên máy giả lập.
#pragma once

#include <string>
#include <vector>

namespace gpuctl {

// args không gồm tên chương trình. prog là cách người dùng gọi gpuctl (argv[0]), dùng trong các gợi ý
// như "sudo ./build/gpuctl ..." để chép lại chạy được ngay. Trả về mã thoát.
int run_cli(const std::vector<std::string>& args, const std::string& prog = "gpuctl");

}  // namespace gpuctl
