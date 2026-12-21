#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>
int main(void) {
    setenv("VK_DRIVER_FILES","/Library/GPUBundles/nvmtl/nvk_icd.json",1);
    VkApplicationInfo ai={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.apiVersion=VK_API_VERSION_1_1};
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};
    VkInstance v;
    if(vkCreateInstance(&ci,NULL,&v)) return 1;
    VkPhysicalDevice d; uint32_t n=1;
    if(vkEnumeratePhysicalDevices(v,&n,&d) || !n) return 2;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 m={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,.pNext=&b};
    vkGetPhysicalDeviceMemoryProperties2(d,&m);
    for(unsigned j=0;j<m.memoryProperties.memoryHeapCount;++j){
       VkMemoryHeap h=m.memoryProperties.memoryHeaps[j];
       printf("heap%u local=%u size=%llu budget=%llu usage=%llu MiB\n",j,h.flags&1,(unsigned long long)(h.size>>20),(unsigned long long)(b.heapBudget[j]>>20),(unsigned long long)(b.heapUsage[j]>>20));
    }
    vkDestroyInstance(v,NULL);
    return 0;
}
